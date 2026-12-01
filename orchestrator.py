"""Supervisor that routes a case through the agents and runs the critic/revise loop."""
from __future__ import annotations

from dataclasses import asdict

from .agents import (CaseRetrievalAgent, CaseState, CriticAgent, InvestigatorAgent, LinkageAgent,
                     ProfileAgent, TriageAgent)
from .data_access import load_alarms
from .history import load_history
from .llm import LLMClient
from .retrieval import build_case_index, build_knowledge_index


class Orchestrator:
    def __init__(self, rebuild_history: bool = False):
        history = load_history(rebuild_history)
        llm = LLMClient()
        self.llm_enabled = llm.available
        self.triage = TriageAgent(build_knowledge_index())
        self.specialists = [LinkageAgent(history), ProfileAgent(history),
                            CaseRetrievalAgent(build_case_index(history.fraud_cases))]
        self.investigator = InvestigatorAgent(llm)
        self.critic = CriticAgent()

    def investigate(self, sales_id: str) -> CaseState:
        st = CaseState(sales_id=sales_id)
        self.triage.run(st)
        if st.alarm is None:
            st.verdict = {"verdict": "NEEDS_REVIEW", "source": "rules", "summary": "No alarm found for this sales_id.",
                          "key_evidence_ids": [], "recommended_actions": []}
            return st
        if st.order is None:
            st.add("router", "R", "Order details unavailable; investigation limited to the model alarm", 0.0)
        else:
            for agent in self.specialists:
                agent.run(st)

        self.investigator.run(st)
        issues = self.critic.run(st)
        if issues and st.verdict["source"] == "llm":
            self.investigator.run(st, feedback=issues)
            issues = self.critic.run(st)
            if issues:  # LLM could not satisfy the critic: fall back to the deterministic verdict
                self.investigator.run(st, use_llm=False)
                st.critic_issues = issues
        st.trace.append(f"critic: {'ok' if not st.critic_issues else '; '.join(st.critic_issues)}")
        return st

    @staticmethod
    def top_alarm_ids(n: int) -> list[str]:
        return load_alarms().sort_values("PREDICTION_SCORE", ascending=False)["sales_id"].head(n).tolist()


def to_dict(st: CaseState) -> dict:
    return asdict(st)


def format_report(st: CaseState, show_outcome: bool = False) -> str:
    out = [f"=== Investigation: {st.sales_id} ==="]
    if st.alarm:
        a = st.alarm
        out.append(f"Alarm: {a['CONFIDENCE_LABEL']} | score {a['PREDICTION_SCORE']} | order time {a['order_timestamp']}")
    if st.order:
        o = st.order
        out.append(f"Order: {o.get('ord_typ_cd')} | {o.get('brand')} | {o.get('handset_model_prod')} | "
                   f"dealer {o.get('dealer_name')} | price {o.get('catalogue_price')}")
    if st.reasons:
        out.append("Model reasons:")
        for r in st.reasons:
            ctx = f" -> {r['context']['title']}" if r["context"] else ""
            out.append(f"  {r['code']}: {r['label']}{ctx}")
    out.append("Evidence:")
    for e in st.evidence:
        out.append(f"  [{e.id}] ({e.weight:+.1f}) {e.text}")
    if st.similar_cases:
        out.append("Similar past cases:")
        for c in st.similar_cases[:5]:
            out.append(f"  {c['label']:<11} sim {c['score']:.2f}  {c['summary']}")
    v = st.verdict
    out.append(f"VERDICT: {v['verdict']}  (evidence score {st.rule_score:.1f}, via {v['source']})")
    out.append(f"Summary: {v['summary']}")
    out.append("Cited evidence: " + ", ".join(v["key_evidence_ids"]))
    if v["recommended_actions"]:
        out.append("Recommended actions:")
        out.extend(f"  - {x}" for x in v["recommended_actions"])
    if st.critic_issues:
        out.append("Critic flags (human review advised): " + "; ".join(st.critic_issues))
    if show_outcome and st.order:
        out.append(f"[Evaluation only] labelled outcome: {'FRAUD' if st.order.get('is_fraud') == 1 else 'NOT FRAUD'}")
    return "\n".join(out)
