"""REST API for the fraud investigation agents. Run from the Telus folder:

    uvicorn FraudInvestigationAgents.api:app --port 8000

Set FRAUD_API_KEY to require an X-API-Key header on /api/v1 routes. Responses never include
identifiers (BAN, subscriber, email, licence, address, DOB) or the labelled outcome.
"""
from __future__ import annotations

import os
import secrets
from contextlib import asynccontextmanager
from dataclasses import asdict
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field, StringConstraints

from .agents import CaseState
from .data_access import load_alarms, price_of
from .orchestrator import Orchestrator

SalesId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
MAX_BATCH = 25


class InvestigationRequest(BaseModel):
    sales_id: SalesId


class BatchRequest(BaseModel):
    sales_ids: list[SalesId] = Field(min_length=1, max_length=MAX_BATCH)


class AlarmOut(BaseModel):
    label: str | None
    prediction_score: float | None
    confidence: float | None
    order_timestamp: str | None


class OrderOut(BaseModel):
    order_type: str | None
    brand: str | None
    handset_model: str | None
    dealer_name: str | None
    catalogue_price: float | None


class ReasonOut(BaseModel):
    code: str
    label: str
    knowledge_title: str | None


class EvidenceOut(BaseModel):
    id: str
    agent: str
    text: str
    weight: float


class SimilarCaseOut(BaseModel):
    label: Literal["FRAUD", "FALSE_ALARM"]
    score: float
    summary: str


class VerdictOut(BaseModel):
    verdict: Literal["LIKELY_FALSE_ALARM", "NEEDS_REVIEW", "LIKELY_FRAUD"]
    source: Literal["rules", "llm"]
    summary: str
    key_evidence_ids: list[str]
    recommended_actions: list[str]


class InvestigationResponse(BaseModel):
    sales_id: str
    alarm: AlarmOut
    order: OrderOut | None
    reasons: list[ReasonOut]
    evidence: list[EvidenceOut]
    similar_cases: list[SimilarCaseOut]
    evidence_score: float
    verdict: VerdictOut
    critic_issues: list[str]
    trace: list[str]


class BatchResponse(BaseModel):
    results: list[InvestigationResponse]
    not_found: list[str]


class TopAlarm(BaseModel):
    sales_id: str
    label: str | None
    prediction_score: float | None


@lru_cache(maxsize=1)
def get_orchestrator() -> Orchestrator:
    return Orchestrator()


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("FRAUD_API_KEY", "")
    if expected and not secrets.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _opt(value, cast):
    return None if value is None else cast(value)


def to_public(st: CaseState) -> InvestigationResponse:
    a, o = st.alarm or {}, st.order
    return InvestigationResponse(
        sales_id=st.sales_id,
        alarm=AlarmOut(
            label=a.get("CONFIDENCE_LABEL"),
            prediction_score=_opt(a.get("PREDICTION_SCORE"), float),
            confidence=_opt(a.get("CONFIDENCE"), float),
            order_timestamp=_opt(a.get("order_timestamp"), str),
        ),
        order=None if not o else OrderOut(
            order_type=o.get("ord_typ_cd"), brand=o.get("brand"), handset_model=o.get("handset_model_prod"),
            dealer_name=o.get("dealer_name"), catalogue_price=price_of(o),
        ),
        reasons=[ReasonOut(code=r["code"], label=r["label"], knowledge_title=(r["context"] or {}).get("title"))
                 for r in st.reasons],
        evidence=[EvidenceOut(**asdict(e)) for e in st.evidence],
        similar_cases=[SimilarCaseOut(label=c["label"], score=round(c["score"], 3), summary=c["summary"])
                       for c in st.similar_cases[:5]],
        evidence_score=round(st.rule_score, 2),
        verdict=VerdictOut(**st.verdict),
        critic_issues=st.critic_issues,
        trace=st.trace,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_orchestrator()  # build the history cache before the first request
    yield


app = FastAPI(title="Fraud Investigation Agents API", version="1.0.0", lifespan=lifespan)
router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])


@app.get("/health")
def health(orch: Orchestrator = Depends(get_orchestrator)) -> dict:
    return {"status": "ok", "mode": "llm+rules" if orch.llm_enabled else "rules"}


@router.post("/investigations", response_model=InvestigationResponse)
def investigate(req: InvestigationRequest, orch: Orchestrator = Depends(get_orchestrator)):
    st = orch.investigate(req.sales_id)
    if st.alarm is None:
        raise HTTPException(status_code=404, detail="No alarm found for this sales_id")
    return to_public(st)


@router.post("/investigations/batch", response_model=BatchResponse)
def investigate_batch(req: BatchRequest, orch: Orchestrator = Depends(get_orchestrator)):
    results, not_found = [], []
    for sid in dict.fromkeys(req.sales_ids):
        st = orch.investigate(sid)
        if st.alarm is None:
            not_found.append(sid)
        else:
            results.append(to_public(st))
    return BatchResponse(results=results, not_found=not_found)


@router.get("/alarms/top", response_model=list[TopAlarm])
def top_alarms(n: int = Query(default=10, ge=1, le=100)):
    df = load_alarms().sort_values("PREDICTION_SCORE", ascending=False).head(n)
    return [TopAlarm(sales_id=str(r.sales_id), label=r.CONFIDENCE_LABEL, prediction_score=float(r.PREDICTION_SCORE))
            for r in df.itertuples()]


app.include_router(router)
