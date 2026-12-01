"""TF-IDF retrieval over (a) domain knowledge and (b) past labelled cases."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from . import config
from .data_access import case_text, load_alarms, load_false_alarm_orders, order_summary


class TfidfIndex:
    def __init__(self, texts: list[str], metas: list[dict], **vec_kwargs):
        self.metas = metas
        self.vec = TfidfVectorizer(sublinear_tf=True, **vec_kwargs)
        self.matrix = self.vec.fit_transform(texts)

    def search(self, query: str, k: int = 5, min_score: float = 0.0, exclude_ids: set[str] | None = None) -> list[dict]:
        if not query.strip():
            return []
        sims = linear_kernel(self.vec.transform([query]), self.matrix).ravel()
        hits = []
        for i in sims.argsort()[::-1]:
            if sims[i] < min_score:
                break
            meta = self.metas[i]
            if exclude_ids and meta.get("sales_id") in exclude_ids:
                continue
            hits.append({**meta, "score": float(sims[i])})
            if len(hits) == k:
                break
        return hits


def reason_code_dictionary() -> dict[str, str]:
    """RC code -> label, derived from the alarm file itself (codes and labels are pipe-aligned)."""
    alarms = load_alarms()
    votes: dict[str, Counter] = defaultdict(Counter)
    for codes, labels in zip(alarms["REASON_CODE"].fillna(""), alarms["POSSIBLE_REASON"].fillna("")):
        c = [x.strip() for x in codes.split("|")]
        r = [x.strip() for x in labels.split("|")]
        if len(c) == len(r):
            for a, b in zip(c, r):
                votes[a][b] += 1
    return {k: v.most_common(1)[0][0] for k, v in votes.items()}


def build_knowledge_index() -> TfidfIndex:
    texts, metas = [], []
    fe = pd.read_csv(config.FEATURE_EXPLANATION_CSV)
    for _, r in fe.iterrows():
        texts.append(f"{r['Category']} {r['Feature']} {r['Description']}")
        metas.append({"source": "Feature Explanation", "title": f"{r['Category']}: {r['Feature']}", "text": str(r["Description"])})

    if config.EDA_NOTES_TXT.exists():
        body = config.EDA_NOTES_TXT.read_text(encoding="utf-8", errors="ignore")
        for block in re.split(r"\n(?=\d+\.\s)", body):
            block = block.strip().strip("*").strip()
            if re.match(r"\d+\.\s", block):
                title, _, rest = block.partition("\n")
                texts.append(block)
                metas.append({"source": "EDA notes", "title": title.strip(), "text": " ".join(rest.split())[:400]})
    return TfidfIndex(texts, metas, ngram_range=(1, 2), stop_words="english")


def build_case_index(fraud_cases: pd.DataFrame) -> TfidfIndex:
    """Confirmed 2025 fraud cases plus the known false alarms from the alarm period."""
    texts, metas = [], []
    for label, df in (("FRAUD", fraud_cases), ("FALSE_ALARM", load_false_alarm_orders())):
        for rec in df.to_dict("records"):
            t = case_text(rec)
            if t:
                texts.append(t)
                metas.append({"sales_id": rec.get("sales_id"), "label": label, "summary": order_summary(rec)})
    return TfidfIndex(texts, metas, token_pattern=r"\S+", lowercase=False)
