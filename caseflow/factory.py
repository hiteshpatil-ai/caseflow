"""Builds a ready-to-run Orchestrator (used by the API, the demo and the tests)."""
from __future__ import annotations

import os
from pathlib import Path

from .audit import AuditLog
from .data import KNOWLEDGE_BASE, build_directory, build_org, generate_cases
from .governance import Governance
from .orchestrator import ActionExecutor
from .orchestrator import Orchestrator
from .policy import AccessPolicy
from .retrieval import HybridRetriever
from .salesforce import LiveSalesforce, MockSalesforce
from .triage import CaseTriageModel

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "triage.pkl"


def train_model(n_train: int = 1500, seed: int = 11) -> CaseTriageModel:
    directory = build_directory()
    cases = generate_cases(n_train, split=0, seed=seed, directory=directory)
    model = CaseTriageModel().fit([f"{c.subject} . {c.description}" for c in cases], [c.label for c in cases])
    model.save(MODEL_PATH)
    return model


def build(live: bool | None = None, audit_path: Path | None = None, dry_run: bool = False) -> Orchestrator:
    live = os.environ.get("CASEFLOW_LIVE") == "1" if live is None else live
    model = CaseTriageModel.load(MODEL_PATH) if MODEL_PATH.exists() else train_model()
    sf = LiveSalesforce() if live else MockSalesforce(build_directory())
    return Orchestrator(
        triage=model,
        retriever=HybridRetriever(KNOWLEDGE_BASE),
        policy=AccessPolicy(ROOT / "config" / "access_policy.json"),
        sf=sf,
        audit=AuditLog(audit_path or ROOT / "logs" / "audit.jsonl"),
        dry_run=dry_run,
    )


def build_governance(org_size: int = 500, audit_path: Path | None = None, dry_run: bool = False,
                     live: bool | None = None) -> Governance:
    live = os.environ.get("CASEFLOW_LIVE") == "1" if live is None else live
    sf = LiveSalesforce() if live else MockSalesforce(build_org(org_size))
    audit = AuditLog(audit_path or ROOT / "logs" / "governance_audit.jsonl")
    return Governance(sf, AccessPolicy(ROOT / "config" / "access_policy.json"), audit,
                      ActionExecutor(sf, audit, dry_run))


def build_team(org: str = "directory", audit_path: Path | None = None, failure_rate: float = 0.0,
               dry_run: bool = False, live: bool | None = None):
    """Builds the multi-agent team. org='directory' (20 users, case demo) or 'org' (500 users, governance)."""
    from .agents.team import AgentTeam, FlakySalesforce
    live = os.environ.get("CASEFLOW_LIVE") == "1" if live is None else live
    model = CaseTriageModel.load(MODEL_PATH) if MODEL_PATH.exists() else train_model()
    if live:
        sf = LiveSalesforce()
    else:
        sf = MockSalesforce(build_directory() if org == "directory" else build_org(500))
        if failure_rate:
            sf = FlakySalesforce(sf, failure_rate)
    return AgentTeam(model, HybridRetriever(KNOWLEDGE_BASE), AccessPolicy(ROOT / "config" / "access_policy.json"),
                     sf, AuditLog(audit_path or ROOT / "logs" / "agents_audit.jsonl"), dry_run)
