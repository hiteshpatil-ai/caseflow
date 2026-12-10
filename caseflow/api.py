"""HTTP service that Salesforce calls when a Case is created.

Salesforce side: a record-triggered Flow on Case (after save, create) calls the Apex class
`CaseFlowCallout`, which POSTs the case to /v1/cases through a Named Credential.
Authentication: shared API key in the `X-API-Key` header (kept in the Named Credential / env var).

Run:  CASEFLOW_API_KEY=change-me uvicorn caseflow.api:app --port 8000
"""
from __future__ import annotations

import hmac
import os
from dataclasses import asdict

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, EmailStr, Field

from .factory import build, build_governance, build_team
from .orchestrator import Case, GuardrailViolation

app = FastAPI(title="CaseFlow: Tier 0/1 IT and Access Case Automation", version="1.0")
orch = build()
gov = build_governance()
team = build_team()
_CAMPAIGNS: dict = {}
_STATS: dict[str, int] = {}


def require_key(x_api_key: str = Header(default="")) -> None:
    expected = os.environ.get("CASEFLOW_API_KEY", "")
    if not expected or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="invalid API key")


class CaseIn(BaseModel):
    case_id: str = Field(min_length=15, max_length=18, pattern=r"^[a-zA-Z0-9]+$")
    subject: str = Field(max_length=255)
    description: str = Field(max_length=32000)
    requester_email: EmailStr


class Decision(BaseModel):
    approver: EmailStr
    approve: bool


@app.get("/health")
def health() -> dict:
    ok, n = orch.audit.verify()
    return {"status": "ok", "audit_chain_valid": ok, "audit_entries": n}


@app.post("/v1/cases", dependencies=[Depends(require_key)])
def create_case(body: CaseIn) -> dict:
    try:
        out = orch.handle(Case(**body.model_dump()))
    except GuardrailViolation as e:
        raise HTTPException(status_code=422, detail=str(e))
    _STATS[out.status] = _STATS.get(out.status, 0) + 1
    return asdict(out)


@app.get("/v1/approvals", dependencies=[Depends(require_key)])
def approvals() -> list[dict]:
    return orch.approvals.pending()


@app.post("/v1/approvals/{approval_id}", dependencies=[Depends(require_key)])
def decide(approval_id: str, body: Decision) -> dict:
    if approval_id not in orch.approvals.items:
        raise HTTPException(status_code=404, detail="unknown approval")
    try:
        return asdict(orch.decide(approval_id, body.approver, body.approve))
    except GuardrailViolation as e:
        raise HTTPException(status_code=403, detail=str(e))


@app.get("/v1/metrics", dependencies=[Depends(require_key)])
def metrics() -> dict:
    total = sum(_STATS.values()) or 1
    return {"total": sum(_STATS.values()), "by_status": _STATS,
            "auto_resolved_pct": round(100 * _STATS.get("AUTO_RESOLVED", 0) / total, 1)}


class ReviewDecision(BaseModel):
    manager: EmailStr
    keep: bool


class RoleChange(BaseModel):
    user_email: EmailStr
    new_role: str = Field(max_length=80)
    source: str = Field(default="HR", max_length=40)


@app.post("/v1/reviews", dependencies=[Depends(require_key)])
def start_review(campaign_id: str = "REVIEW-Q1") -> dict:
    camp = gov.scan(campaign_id)
    _CAMPAIGNS[campaign_id] = camp
    return {"campaign_id": campaign_id, **gov.summary(camp),
            "by_manager": {m: len(f) for m, f in camp.by_manager().items()}}


@app.get("/v1/reviews/{campaign_id}/{manager}", dependencies=[Depends(require_key)])
def manager_queue(campaign_id: str, manager: EmailStr) -> list[dict]:
    camp = _CAMPAIGNS.get(campaign_id)
    if camp is None:
        raise HTTPException(status_code=404, detail="unknown campaign")
    return [asdict(f) for f in camp.by_manager().get(manager, []) if f.decision is None]


@app.post("/v1/reviews/{campaign_id}/findings/{finding_id}", dependencies=[Depends(require_key)])
def review_decision(campaign_id: str, finding_id: str, body: ReviewDecision) -> dict:
    camp = _CAMPAIGNS.get(campaign_id)
    if camp is None:
        raise HTTPException(status_code=404, detail="unknown campaign")
    try:
        return asdict(gov.decide(camp, finding_id, body.manager, body.keep))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except StopIteration:
        raise HTTPException(status_code=404, detail="unknown finding")


@app.post("/v1/reviews/{campaign_id}/close", dependencies=[Depends(require_key)])
def close_review(campaign_id: str) -> dict:
    camp = _CAMPAIGNS.get(campaign_id)
    if camp is None:
        raise HTTPException(status_code=404, detail="unknown campaign")
    return gov.close(camp)


@app.post("/v1/events/role-change", dependencies=[Depends(require_key)])
def role_change(body: RoleChange) -> dict:
    try:
        return gov.role_change(body.user_email, body.new_role, body.source)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/v2/cases", dependencies=[Depends(require_key)])
def create_case_agents(body: CaseIn) -> dict:
    """Same input as /v1/cases, solved by the multi-agent team. Returns the outcome and the agent conversation."""
    out = team.submit(body.case_id, body.subject, body.description, body.requester_email)
    return {"outcome": out, "conversation": team.transcript(body.case_id)}


@app.post("/v2/approvals/{approval_id}", dependencies=[Depends(require_key)])
def decide_v2(approval_id: str, body: Decision) -> dict:
    if approval_id not in team.approval.pending:
        raise HTTPException(status_code=404, detail="unknown approval")
    try:
        return team.approval.decide(approval_id, body.approver, body.approve)
    except GuardrailViolation as e:
        raise HTTPException(status_code=403, detail=str(e))
