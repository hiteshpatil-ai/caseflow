import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from caseflow.audit import AuditLog  # noqa: E402
from caseflow.data import build_directory  # noqa: E402
from caseflow.extract import extract_access_request  # noqa: E402
from caseflow.factory import build, train_model  # noqa: E402
from caseflow.orchestrator import Case, GuardrailViolation  # noqa: E402
from caseflow.policy import AccessPolicy  # noqa: E402

POLICY = AccessPolicy(ROOT / "config" / "access_policy.json")


@pytest.fixture(scope="module", autouse=True)
def model():
    return train_model(n_train=800)


@pytest.fixture
def orch(tmp_path):
    return build(live=False, audit_path=tmp_path / "audit.jsonl")


def _user(orch, role):
    return next(u for u in orch.sf.users.values() if u.role == role)


def test_extracts_email_group_and_duration():
    d = build_directory()
    email = next(iter(d))
    r = extract_access_request(f"Please grant {email} access to Data Export for 2 weeks. Approved by my manager.",
                               "x@example.com", d)
    assert (r.target_email, r.psg_api_name, r.duration_days, r.manager_approval_stated) == (email, "Data_Export", 14, True)


def test_low_risk_eligible_request_is_granted_with_expiry(orch):
    u = _user(orch, "Sales Rep")
    out = orch.handle(Case("500000000000000001", "Access", f"Please grant {u.email} access to Reports Viewer for 7 days.",
                           u.email))
    assert out.status == "AUTO_RESOLVED"
    assert orch.sf.assignments[-1]["PermissionSetGroup"] == "Reports_Viewer"
    assert orch.sf.assignments[-1]["ExpirationDate"]


def test_ineligible_role_is_rejected_not_granted(orch):
    u = _user(orch, "Sales Rep")
    out = orch.handle(Case("500000000000000002", "Access", f"Please grant {u.email} access to Data Export for 7 days.",
                           u.email))
    assert out.status == "REJECTED_BY_POLICY"
    assert not orch.sf.assignments


def test_high_risk_needs_every_approver_and_caps_duration(orch):
    u = _user(orch, "Sales Ops")
    out = orch.handle(Case("500000000000000003", "Access",
                           f"Please grant {u.email} access to Data Export for 90 days.", u.email))
    assert out.status == "PENDING_APPROVAL"
    ap = orch.approvals.items[out.approval_id]
    assert ap.days == 7 and len(ap.approvers) == 2
    orch.decide(ap.approval_id, ap.approvers[0], True)
    assert ap.status == "PENDING" and not orch.sf.assignments   # one approval is not enough
    orch.decide(ap.approval_id, ap.approvers[1], True)
    assert ap.status == "APPROVED" and orch.sf.assignments


def test_unlisted_approver_is_blocked(orch):
    u = _user(orch, "Sales Ops")
    out = orch.handle(Case("500000000000000004", "Access",
                           f"Please grant {u.email} access to Sales Ops Admin for 7 days.", u.email))
    with pytest.raises(GuardrailViolation):
        orch.decide(out.approval_id, "someone.else@example.com", True)


def test_non_allowlisted_action_and_duplicates(orch):
    with pytest.raises(GuardrailViolation):
        orch.exec.run("C1", "delete_user", [])
    assert orch.exec.run("C1", "post_comment", [], case_id="C1", body="hi") != "skipped-duplicate"
    assert orch.exec.run("C1", "post_comment", [], case_id="C1", body="hi") == "skipped-duplicate"


def test_how_to_answers_with_citation(orch):
    u = next(iter(orch.sf.users.values()))
    out = orch.handle(Case("500000000000000005", "How do I export a report to Excel?",
                           "How do I export a report to Excel?", u.email))
    assert out.status == "AUTO_RESOLVED" and out.kb_article == "KB-001"


def test_offboarding_freezes_then_waits_for_approval(orch):
    leaver = list(orch.sf.users.values())[7]
    requester = list(orch.sf.users.values())[0]
    out = orch.handle(Case("500000000000000006", "Leaver",
                           f"{leaver.email} is leaving the company on Friday, please remove their access",
                           requester.email))
    if out.status != "HUMAN_REVIEW":            # only acts when confident enough
        assert leaver.frozen and out.status == "PENDING_APPROVAL"


def test_audit_chain_detects_tampering(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    for i in range(5):
        log.write(f"C{i}", "test", "event", {"i": i})
    assert log.verify() == (True, 5)
    lines = (tmp_path / "a.jsonl").read_text().splitlines()
    lines[2] = lines[2].replace('"i": 2', '"i": 99')
    (tmp_path / "a.jsonl").write_text("\n".join(lines) + "\n")
    assert log.verify()[0] is False


def test_api_requires_key_and_validates_input(monkeypatch):
    monkeypatch.setenv("CASEFLOW_API_KEY", "test-key")
    from fastapi.testclient import TestClient
    from caseflow.api import app
    client = TestClient(app)
    body = {"case_id": "500000000000000009", "subject": "Locked out", "description": "Locked out after attempts",
            "requester_email": next(iter(build_directory()))}
    assert client.post("/v1/cases", json=body).status_code == 401
    assert client.post("/v1/cases", json=body, headers={"X-API-Key": "test-key"}).status_code == 200
    bad = dict(body, case_id="x' OR 1=1")
    assert client.post("/v1/cases", json=bad, headers={"X-API-Key": "test-key"}).status_code == 422


def test_truncated_email_in_subject_does_not_hide_real_email():
    d = build_directory()
    email = "arjun.patel@example.com"
    text = f"Could you provision Reports Viewer for {email[:-1]}. Could you provision Reports Viewer for {email}?"
    assert extract_access_request(text, "x@example.com", d).target_email == email


# ---------------------------------------------------------------- governance
from caseflow.factory import build_governance  # noqa: E402


@pytest.fixture
def gov(tmp_path):
    return build_governance(120, audit_path=tmp_path / "gov.jsonl")


def test_scan_finds_inactive_ineligible_and_high_risk(gov):
    camp = gov.scan("T")
    issues = {f.issue for f in camp.findings}
    assert {"INACTIVE_USER", "INELIGIBLE_ACCESS"} <= issues
    assert len(camp.findings) < camp.total_assignments_in_org   # managers only see flagged lines


def test_manager_reject_revokes_and_wrong_manager_blocked(gov):
    camp = gov.scan("T")
    f = next(x for x in camp.findings if x.issue == "INELIGIBLE_ACCESS")
    with pytest.raises(PermissionError):
        gov.decide(camp, f.finding_id, "intruder@example.com", False)
    gov.decide(camp, f.finding_id, f.manager_email, keep=False)
    assert f.psg not in gov.sf.get_user(f.user_email).psgs


def test_unreviewed_high_risk_is_revoked_at_deadline(gov):
    camp = gov.scan("T")
    high = [f for f in camp.findings if f.risk == "high" and f.psg]
    gov.close(camp)
    assert all(f.decision == "REVOKE" for f in high)


def test_role_change_removes_ineligible_and_adds_baseline(gov):
    u = next(x for x in gov.sf.all_users() if x.role == "Sales Ops" and not x.frozen)
    result = gov.role_change(u.email, "Support Agent")
    assert all(gov.policy.eligible("Support Agent", p) for p in gov.sf.get_user(u.email).psgs)
    assert "Service_Core" in gov.sf.get_user(u.email).psgs and result["to"] == "Support Agent"


# ---------------------------------------------------------------- multi-agent team
from caseflow.agents.bus import MAX_HOPS, Message, MessageBus  # noqa: E402
from caseflow.factory import build_team  # noqa: E402


@pytest.fixture
def team(tmp_path):
    return build_team(audit_path=tmp_path / "agents.jsonl")


def test_agents_collaborate_on_login_case(team):
    u = next(iter(team.sf.users.values()))
    out = team.submit("500000000000000101", "Locked out", "I'm locked out of Salesforce after too many attempts, please help",
                      u.email)
    topics = [m.topic for m in team.bus.conversation("500000000000000101")]
    assert out["status"] == "AUTO_RESOLVED"
    assert topics.index("kb.query") < topics.index("kb.answer") < topics.index("action.request")  # identity asked knowledge


def test_only_executor_changes_salesforce(team):
    u = next(x for x in team.sf.users.values() if x.role == "Sales Rep")
    team.submit("500000000000000102", "Access", f"Please grant {u.email} access to Reports Viewer for 7 days.", u.email)
    senders = {m.sender for m in team.bus.trace if m.topic in ("action.verify", "action.done", "action.failed")}
    assert senders == {"executor"}
    assert any(m.topic == "action.verified" for m in team.bus.trace)


def test_monitor_retries_lock_errors_then_dead_letters(tmp_path):
    t = build_team(audit_path=tmp_path / "a.jsonl", failure_rate=1.0)   # every change fails
    u = next(x for x in t.sf.users.values() if x.role == "Sales Rep")
    t.submit("500000000000000103", "Access", f"Please grant {u.email} access to Reports Viewer for 7 days.", u.email)
    assert t.monitor.dead_letters and t.monitor.retries <= 2 * len(t.monitor.dead_letters)
    assert "Reports_Viewer" not in u.psgs


def test_two_approvals_needed_and_intruder_blocked(team):
    u = next(x for x in team.sf.users.values() if x.role == "Sales Ops")
    out = team.submit("500000000000000104", "Access", f"Please grant {u.email} access to Data Export for 5 days.", u.email)
    assert out["status"] == "PENDING_APPROVAL"
    aid, a = next(iter(team.approval.pending.items()))
    with pytest.raises(GuardrailViolation):
        team.approval.decide(aid, "intruder@example.com", True)
    team.approval.decide(aid, a["approvers"][0], True)
    assert "Data_Export" not in team.sf.get_user(u.email).psgs
    team.approval.decide(aid, a["approvers"][1], True)
    assert "Data_Export" in team.sf.get_user(u.email).psgs


def test_bus_hop_limit_stops_ping_pong():
    bus, seen = MessageBus(), []
    bus.subscribe("ping", lambda m: [m.reply("ping", "a", {})])
    bus.subscribe("*", lambda m: seen.append(m.topic))
    bus.publish(Message("ping", "test", "C1"))
    bus.run()
    assert "human.review" in seen and len(seen) <= MAX_HOPS + 3
