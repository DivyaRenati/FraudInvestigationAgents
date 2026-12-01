import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from FraudInvestigationAgents import api
from FraudInvestigationAgents.agents import CaseState, Evidence

EMAIL, BAN = "victim@example.com", "123456789"


class FakeOrchestrator:
    llm_enabled = False

    def investigate(self, sales_id):
        if sales_id == "MISSING":
            return CaseState(sales_id=sales_id, verdict={
                "verdict": "NEEDS_REVIEW", "source": "rules", "summary": "No alarm found",
                "key_evidence_ids": [], "recommended_actions": []})
        return CaseState(
            sales_id=sales_id,
            alarm={"CONFIDENCE_LABEL": "CONFIRMED_FRAUD", "PREDICTION_SCORE": 0.97, "CONFIDENCE": 97.4,
                   "order_timestamp": "2026-01-05 10:00:00 UTC", "ban": BAN},
            order={"ord_typ_cd": "RENEWAL", "brand": "Apple", "handset_model_prod": "iPhone 15",
                   "dealer_name": "Store 1", "catalogue_price": "1299.00", "email_address": EMAIL,
                   "k_email": EMAIL.upper(), "k_ban": BAN, "is_fraud": 1},
            reasons=[{"code": "RC1", "label": "Account age", "context": {"title": "Account: age"}}],
            evidence=[Evidence("T1", "triage", "Model alarm: CONFIRMED_FRAUD", 1.5),
                      Evidence("L1", "linkage", "BAN appears in 3 2025 order(s), 2 labelled fraud", 3.0)],
            similar_cases=[{"sales_id": "OTHER", "label": "FRAUD", "score": 0.81, "summary": "RENEWAL / Apple"}],
            rule_score=4.5,
            verdict={"verdict": "LIKELY_FRAUD", "source": "rules", "summary": "Likely fraud.",
                     "key_evidence_ids": ["T1", "L1"], "recommended_actions": ["Hold fulfilment"]},
            trace=["triage: alarm found"],
        )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
    api.app.dependency_overrides[api.get_orchestrator] = FakeOrchestrator
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_health_reports_mode(client):
    assert client.get("/health").json() == {"status": "ok", "mode": "rules"}


def test_investigation_returns_verdict_and_evidence(client):
    r = client.post("/api/v1/investigations", json={"sales_id": "ES1"})
    body = r.json()
    assert r.status_code == 200
    assert body["verdict"]["verdict"] == "LIKELY_FRAUD" and body["evidence_score"] == 4.5
    assert [e["id"] for e in body["evidence"]] == ["T1", "L1"]
    assert body["order"]["catalogue_price"] == 1299.0 and body["reasons"][0]["knowledge_title"] == "Account: age"


def test_response_excludes_identifiers_and_outcome(client):
    text = json.dumps(client.post("/api/v1/investigations", json={"sales_id": "ES1"}).json()).lower()
    assert EMAIL not in text and BAN not in text and "is_fraud" not in text and "other" not in text


def test_unknown_sales_id_returns_404(client):
    assert client.post("/api/v1/investigations", json={"sales_id": "MISSING"}).status_code == 404


@pytest.mark.parametrize("bad", ["../etc", "a b", "", "x" * 65])
def test_invalid_sales_id_is_rejected(client, bad):
    assert client.post("/api/v1/investigations", json={"sales_id": bad}).status_code == 422


def test_batch_splits_found_and_not_found_and_dedupes(client):
    r = client.post("/api/v1/investigations/batch", json={"sales_ids": ["ES1", "MISSING", "ES1", "ES2"]})
    body = r.json()
    assert [x["sales_id"] for x in body["results"]] == ["ES1", "ES2"] and body["not_found"] == ["MISSING"]


def test_batch_size_is_limited(client):
    too_many = [f"ES{i}" for i in range(api.MAX_BATCH + 1)]
    assert client.post("/api/v1/investigations/batch", json={"sales_ids": too_many}).status_code == 422
    assert client.post("/api/v1/investigations/batch", json={"sales_ids": []}).status_code == 422


def test_api_key_is_enforced_only_when_configured(client, monkeypatch):
    body = {"sales_id": "ES1"}
    assert client.post("/api/v1/investigations", json=body).status_code == 200
    monkeypatch.setenv("FRAUD_API_KEY", "s3cret")
    assert client.post("/api/v1/investigations", json=body).status_code == 401
    assert client.post("/api/v1/investigations", json=body, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/api/v1/investigations", json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_top_alarms_sorted_by_score_and_limited(client, monkeypatch):
    df = pd.DataFrame({"sales_id": ["a", "b", "c"], "CONFIDENCE_LABEL": ["LOW", "HIGH", "MID"],
                       "PREDICTION_SCORE": [0.1, 0.9, 0.5], "ban": ["1", "2", "3"]})
    monkeypatch.setattr(api, "load_alarms", lambda: df)
    rows = client.get("/api/v1/alarms/top", params={"n": 2}).json()
    assert [r["sales_id"] for r in rows] == ["b", "c"] and "ban" not in rows[0]
    assert client.get("/api/v1/alarms/top", params={"n": 0}).status_code == 422
