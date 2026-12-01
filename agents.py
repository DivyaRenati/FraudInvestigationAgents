"""Specialist agents. Each reads/writes a shared CaseState and contributes weighted, PII-free evidence."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import config
from .data_access import account_age_days, case_text, get_alarm, get_order, price_of
from .history import History
from .llm import LLMClient
from .retrieval import TfidfIndex

VERDICTS = ["LIKELY_FALSE_ALARM", "NEEDS_REVIEW", "LIKELY_FRAUD"]


@dataclass
class Evidence:
    id: str
    agent: str
    text: str
    weight: float


@dataclass
class CaseState:
    sales_id: str
    alarm: dict | None = None
    order: dict | None = None
    reasons: list[dict] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    similar_cases: list[dict] = field(default_factory=list)
    rule_score: float = 0.0
    verdict: dict = field(default_factory=dict)
    critic_issues: list[str] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)

    def add(self, agent: str, prefix: str, text: str, weight: float = 0.0) -> None:
        n = sum(e.id.startswith(prefix) for e in self.evidence) + 1
        self.evidence.append(Evidence(f"{prefix}{n}", agent, text, weight))


class TriageAgent:
    """Loads the alarm and its order, decodes model reason codes and attaches knowledge-base context."""
    name = "triage"

    def __init__(self, knowledge: TfidfIndex):
        self.knowledge = knowledge

    def run(self, st: CaseState) -> None:
        st.alarm = get_alarm(st.sales_id)
        st.order = get_order(st.sales_id)
        if st.alarm is None:
            st.trace.append("triage: alarm not found")
            return
        codes = [c.strip() for c in str(st.alarm.get("REASON_CODE") or "").split("|") if c.strip()]
        labels = [r.strip() for r in str(st.alarm.get("POSSIBLE_REASON") or "").split("|") if r.strip()]
        for code, label in zip(codes, labels):
            hit = self.knowledge.search(label, k=1, min_score=0.1)
            st.reasons.append({"code": code, "label": label, "context": hit[0] if hit else None})

        label = st.alarm.get("CONFIDENCE_LABEL")
        st.add(self.name, "T", f"Model alarm: {label}, score {st.alarm.get('PREDICTION_SCORE')}, "
               f"confidence {st.alarm.get('CONFIDENCE')}", config.MODEL_LABEL_WEIGHT.get(label, 0.0))
        if labels:
            st.add(self.name, "T", "Model top reasons: " + "; ".join(labels))
        st.trace.append(f"triage: alarm found, order {'found' if st.order else 'NOT found'}")


class LinkageAgent:
    """Checks whether the order's identifiers are tied to previously labelled fraud."""
    name = "linkage"

    def __init__(self, history: History):
        self.history = history

    def run(self, st: CaseState) -> None:
        if not st.order:
            return
        for entity, key, label, weight in config.LINK_CHECKS:
            label = label[0].upper() + label[1:]
            stat = self.history.lookup(entity, st.order.get(key))
            if stat is None:
                if st.order.get(key):
                    st.add(self.name, "L", f"{label} not seen in 2025 orders")
                continue
            if stat["fraud"] > 0:
                st.add(self.name, "L", f"{label} appears in {stat['orders']} 2025 order(s), "
                       f"{stat['fraud']} labelled fraud, across {stat['bans']} BAN(s)", weight)
            elif entity in ("email", "ban", "subscriber") and stat["orders"] >= 3:
                st.add(self.name, "L", f"{label} has {stat['orders']} clean 2025 orders", -0.5)
            if entity == "email" and stat["bans"] >= 3:
                st.add(self.name, "L", f"Email address is shared across {stat['bans']} BANs", 1.0)
            if entity == "address" and stat["bans"] >= 5:
                st.add(self.name, "L", f"Shipping address is shared across {stat['bans']} BANs", 0.5)
        st.trace.append("linkage: done")


class ProfileAgent:
    """Order-level risk signals: account age, price and dealer fraud rate."""
    name = "profile"

    def __init__(self, history: History):
        self.history = history

    def run(self, st: CaseState) -> None:
        if not st.order:
            return
        age = account_age_days(st.order)
        if age is not None:
            # Among Jan 2026 alarms, young accounts were mostly NOT later labelled fraud (13-45%) vs ~87% for older ones.
            w = -1.5 if age < 30 else -1.0 if age < 90 else 0.5
            st.add(self.name, "P", f"Account was {age:.0f} day(s) old at order time", w)
        if st.order.get("ord_typ_cd") == "ACTIVATION":
            st.add(self.name, "P", "New activation order (renewals dominate confirmed fraud in the alarm set)", -1.0)
        if st.order.get("account_type") not in (None, "IR"):
            st.add(self.name, "P", f"Non-consumer account type {st.order.get('account_type')}", -0.5)
        price = price_of(st.order)
        if price is not None and price >= config.HIGH_PRICE:
            st.add(self.name, "P", f"High-value device (catalogue price {price:.0f})")

        dealer = self.history.lookup("dealer", st.order.get("k_dealer"))
        if dealer and dealer["orders"] >= config.DEALER_MIN_ORDERS:
            rate = dealer["fraud"] / dealer["orders"]
            ratio = rate / self.history.base_rate if self.history.base_rate else 0.0
            # Alarms at the highest-risk dealers were the least likely to be labelled fraud (46%), so no uplift.
            w = -0.5 if ratio >= 1.5 else 0.0
            st.add(self.name, "P", f"Dealer fraud rate {rate:.2%} over {dealer['orders']} orders "
                   f"({ratio:.1f}x the 2025 baseline of {self.history.base_rate:.2%})", w)
        st.trace.append("profile: done")


class CaseRetrievalAgent:
    """RAG step: retrieves similar confirmed-fraud and known-false-alarm orders."""
    name = "cases"

    def __init__(self, index: TfidfIndex):
        self.index = index

    def run(self, st: CaseState) -> None:
        if not st.order:
            return
        hits = self.index.search(case_text(st.order), k=8, exclude_ids={st.sales_id})
        st.similar_cases = hits
        top = hits[:5]
        fraud = [h for h in top if h["label"] == "FRAUD"]
        fp = [h for h in top if h["label"] == "FALSE_ALARM"]
        if top:
            mean_fraud = sum(h["score"] for h in fraud) / len(fraud) if fraud else 0.0
            # Fraud similarity is a weak signal and known false alarms resemble fraud just as closely; informational only.
            st.add(self.name, "C", f"{len(fraud)} of the 5 most similar past cases are confirmed fraud "
                   f"(mean similarity {mean_fraud:.2f})")
        if fp and fp[0]["score"] >= 0.6:
            st.add(self.name, "C", f"Closely resembles a known false alarm (similarity {fp[0]['score']:.2f})")
        st.trace.append(f"cases: {len(hits)} similar cases retrieved")


def _verdict_for(score: float) -> str:
    if score >= config.FRAUD_SCORE_MIN:
        return "LIKELY_FRAUD"
    if score <= config.FALSE_ALARM_SCORE_MAX:
        return "LIKELY_FALSE_ALARM"
    return "NEEDS_REVIEW"


def _actions(verdict: str, st: CaseState) -> list[str]:
    linked = any(e.agent == "linkage" and e.weight >= 2 for e in st.evidence)
    if verdict == "LIKELY_FRAUD":
        acts = ["Hold fulfilment and escalate to fraud operations",
                "Verify identity with the account holder via contact details already on file"]
    elif verdict == "NEEDS_REVIEW":
        acts = ["Manual KYC check before fulfilment", "Review the weighted evidence below for the deciding factor"]
    else:
        acts = ["Release the order", "Record as a false alarm for model feedback"]
    if linked:
        acts.append("Review the linked prior-fraud orders for the shared identifiers")
    return acts


class InvestigatorAgent:
    """Combines evidence into a verdict; uses an LLM for the narrative when configured."""
    name = "investigator"

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, st: CaseState, feedback: list[str] | None = None, use_llm: bool = True) -> None:
        st.rule_score = sum(e.weight for e in st.evidence)
        rule_verdict = _verdict_for(st.rule_score)
        st.verdict = {
            "verdict": rule_verdict, "source": "rules", "summary": self._fallback_summary(st, rule_verdict),
            "key_evidence_ids": [e.id for e in sorted(st.evidence, key=lambda e: -abs(e.weight))[:4] if e.weight],
            "recommended_actions": _actions(rule_verdict, st),
        }
        if not use_llm or not self.llm.available:
            return
        out = self.llm.chat_json(*self._prompt(st, rule_verdict, feedback))
        if out and out.get("verdict") in VERDICTS:
            st.verdict = {
                "verdict": out["verdict"], "source": "llm", "summary": str(out.get("summary", "")),
                "key_evidence_ids": [str(i) for i in out.get("key_evidence_ids", [])],
                "recommended_actions": [str(a) for a in out.get("recommended_actions", [])]
                or _actions(out["verdict"], st),
            }

    @staticmethod
    def _fallback_summary(st: CaseState, verdict: str) -> str:
        pos = [e.text for e in sorted(st.evidence, key=lambda e: -e.weight) if e.weight > 0][:3]
        neg = [e.text for e in sorted(st.evidence, key=lambda e: e.weight) if e.weight < 0][:2]
        s = f"{verdict.replace('_', ' ').title()} (evidence score {st.rule_score:.1f})."
        if pos:
            s += " Supporting fraud: " + "; ".join(pos) + "."
        if neg:
            s += " Against: " + "; ".join(neg) + "."
        return s

    @staticmethod
    def _prompt(st: CaseState, rule_verdict: str, feedback: list[str] | None) -> tuple[str, str]:
        system = (
            "You are a senior telecom fraud investigator reviewing a model alarm. Use ONLY the evidence provided. "
            "Return JSON with keys: verdict (LIKELY_FRAUD | NEEDS_REVIEW | LIKELY_FALSE_ALARM), summary (max 4 "
            "sentences), key_evidence_ids (ids you relied on), recommended_actions (list of short strings)."
        )
        payload = {
            "evidence": [{"id": e.id, "text": e.text, "weight": e.weight} for e in st.evidence],
            "rule_score": st.rule_score,
            "rule_verdict": rule_verdict,
            "reviewer_feedback": feedback or [],
        }
        return system, json.dumps(payload)


class CriticAgent:
    """Checks the verdict is grounded in, and consistent with, the evidence."""
    name = "critic"

    def run(self, st: CaseState) -> list[str]:
        v = st.verdict
        issues = []
        ids = {e.id for e in st.evidence}
        cited = v.get("key_evidence_ids", [])
        if not cited:
            issues.append("Verdict cites no evidence")
        if any(i not in ids for i in cited):
            issues.append("Verdict cites evidence ids that do not exist")
        gap = abs(VERDICTS.index(v["verdict"]) - VERDICTS.index(_verdict_for(st.rule_score)))
        if gap > 1:
            issues.append("Verdict contradicts the evidence score by more than one level")
        if v["verdict"] == "LIKELY_FRAUD" and not any(e.weight > 0 and e.agent != "triage" for e in st.evidence):
            issues.append("Fraud verdict rests only on the model alarm with no independent corroboration")
        st.critic_issues = issues
        return issues
