"""Multi-agent demo: 15 agents solve a 300-case stream, approvals, a quarterly access review and role changes,
with 10% of Salesforce actions failing on purpose so the Monitor agent has to recover.

Run:  python scripts/run_agents.py      -> reports/agents_report.html + reports/agents_metrics.json
"""
from __future__ import annotations

import html
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from caseflow.agents.bus import Message  # noqa: E402
from caseflow.data import ROLES, generate_cases  # noqa: E402
from caseflow.factory import MODEL_PATH, build_team, train_model  # noqa: E402
from caseflow.orchestrator import GuardrailViolation  # noqa: E402
from run_demo import MANUAL_MIN, SAVED_BY_OUTCOME  # noqa: E402

JOBS = {
    "intake": "Receives the case from Salesforce and normalises it",
    "triage": "ML classification and confidence; optional LLM second opinion",
    "knowledge": "Answers from the knowledge base with citations; answers other agents' questions",
    "policy": "Decides eligibility, risk, approvers and duration",
    "access": "Handles access requests end to end",
    "identity": "Logins and leavers; asks Knowledge before replying",
    "diagnosis": "Prepares targeted checks for visibility cases; asks Policy for the role's bundles",
    "incident": "Sets priority, spots duplicates, signals Problem",
    "service_desk": "Hands cases to people with the agents' notes",
    "executor": "The only agent allowed to change Salesforce (guardrails)",
    "monitor": "Retries temporary failures, dead-letters the rest, reconciles access changes",
    "governance": "Quarterly access reviews, org health and role changes",
    "approval": "Collects approvals from managers and access owners",
    "problem": "Finds recurring issues and what to automate next",
    "audit": "Hears every message; writes the tamper-evident log",
}


def main() -> dict:
    logs, reports = ROOT / "logs", ROOT / "reports"
    shutil.rmtree(logs, ignore_errors=True)
    reports.mkdir(exist_ok=True)
    if not MODEL_PATH.exists():
        train_model()
    rnd = random.Random(5)

    # 1. Case stream ---------------------------------------------------------------------------------------
    team = build_team(audit_path=logs / "agents_audit.jsonl", failure_rate=0.10)
    stream = generate_cases(300, split=1, seed=2026, directory=team.sf.users, eligibility=team.policy.eligibility)
    for c in stream:
        team.submit(c.case_id, c.subject, c.description, c.requester_email)

    # 2. Approvers respond (85% approve) and one intruder tries to approve --------------------------------
    for aid, a in list(team.approval.pending.items()):
        approve = rnd.random() < 0.85
        for who in a["approvers"]:
            team.approval.decide(aid, who, approve)
            if not approve:
                break
    blocked = False
    try:
        aid = next(iter(team.approval.pending))
        team.approval.pending[aid]["status"] = "PENDING"
        team.approval.decide(aid, "intruder@example.com", True)
    except GuardrailViolation:
        blocked = True
        team.approval.pending[aid]["status"] = "APPROVED"

    outcomes = {c.case_id: team.outcomes.get(c.case_id, {"status": "HUMAN_REVIEW"}) for c in stream}
    status = Counter(o["status"] for o in outcomes.values())
    labels = {c.case_id: c.label for c in stream}
    manual = sum(MANUAL_MIN[labels[i]] for i in outcomes)
    saved = sum(MANUAL_MIN[labels[i]] * SAVED_BY_OUTCOME[o["status"]] for i, o in outcomes.items())
    case_msgs = [m for m in team.bus.trace if m.case_id in outcomes]
    senders = Counter(m.sender for m in team.bus.trace)
    ok, entries = team.audit.verify()

    # 3. Governance through the agents (500-user org) -------------------------------------------------------
    gteam = build_team(org="org", audit_path=logs / "agents_governance_audit.jsonl", failure_rate=0.05)
    gteam.bus.publish(Message("governance.scan", "scheduler", "REVIEW-2026-Q4"))
    gteam.bus.run()
    gov, camp = gteam.governance.gov, gteam.governance.campaigns["REVIEW-2026-Q4"]
    for f in camp.findings:
        if rnd.random() < 0.8:
            gov.decide(camp, f.finding_id, f.manager_email,
                       rnd.random() < (0.6 if f.recommendation == "RECERTIFY" else 0.15))
    gteam.bus.run()
    review = gov.close(camp)
    gteam.bus.run()
    movers = [u for u in gteam.sf.all_users() if not u.frozen]
    for u in rnd.sample(movers, 40):
        gteam.bus.publish(Message("governance.role_change", "hr_system", f"MOVER-{u.id}",
                                  {"user_email": u.email, "new_role": rnd.choice([r for r in ROLES if r != u.role])}))
    gteam.bus.run()
    changes = [m.payload for m in gteam.bus.trace if m.topic == "governance.role_changed"]
    rescan = gov.summary(gov.scan("RESCAN"))
    gok, gentries = gteam.audit.verify()

    # 4. Problem management -------------------------------------------------------------------------------
    problems = team.problem.report(k=8)

    # 5. Transcripts of agents working together -----------------------------------------------------------
    def first(pred):
        return next((c.case_id for c in stream if pred(c.case_id)), None)
    retried = {m.case_id for m in team.bus.trace if m.topic == "action.failed"}
    picks = {
        "Access request that needed two approvals": first(lambda i: any(
            m.topic == "approval.decision" for m in team.bus.conversation(i)) and len(
            [m for m in team.bus.conversation(i) if m.topic == "approval.decision"]) >= 2),
        "Login issue: Identity asks Knowledge, then acts": first(
            lambda i: outcomes[i].get("category") == "login_issue" and outcomes[i]["status"] == "AUTO_RESOLVED"),
        "Visibility issue: Diagnosis asks Policy": first(lambda i: outcomes[i].get("category") == "record_visibility"
                                                         and outcomes[i]["status"] == "ROUTED_WITH_DIAGNOSIS"),
        "Salesforce failure: Monitor retries and recovers": first(lambda i: i in retried and any(
            m.topic == "action.done" for m in team.bus.conversation(i))),
    }
    transcripts = {k: team.transcript(v) for k, v in picks.items() if v}

    metrics = {
        "agents": len(team.agents), "agent_names": team.agent_names,
        "cases": len(outcomes), "by_status": dict(status),
        "closed_without_human_pct": round(100 * (status["AUTO_RESOLVED"] + status["REJECTED_BY_POLICY"]) / len(outcomes), 1),
        "auto_resolved_pct": round(100 * status["AUTO_RESOLVED"] / len(outcomes), 1),
        "pct_effort_saved": round(100 * saved / manual, 1),
        "messages_exchanged": len(case_msgs), "avg_messages_per_case": round(len(case_msgs) / len(outcomes), 1),
        "messages_by_agent": dict(senders),
        "resilience": {"failures_injected": dict(team.sf.injected), "retries": team.monitor.retries,
                       "dead_letters": len(team.monitor.dead_letters),
                       "reconciliation": dict(team.monitor.reconciled)},
        "approvals": {"requested": len(team.approval.pending),
                      "approved": sum(a["status"] == "APPROVED" for a in team.approval.pending.values()),
                      "denied": sum(a["status"] == "DENIED" for a in team.approval.pending.values()),
                      "intruder_blocked": blocked},
        "audit": {"entries": entries, "chain_valid": ok},
        "governance": {"review": review, "rescan_after": {k: rescan[k] for k in
                                                          ("inactive_users", "ineligible_access", "high_risk_recertifications")},
                       "role_changes": len(changes), "access_removed": sum(len(c["removed"]) for c in changes),
                       "baseline_added": sum(len(c["added"]) for c in changes),
                       "failures_injected": dict(gteam.sf.injected), "retries": gteam.monitor.retries,
                       "dead_letters": len(gteam.monitor.dead_letters), "audit_entries": gentries, "audit_valid": gok},
        "problems": problems, "transcripts": transcripts,
    }
    (reports / "agents_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (reports / "agents_report.html").write_text(_html(metrics))
    print(json.dumps({k: metrics[k] for k in ("agents", "cases", "by_status", "closed_without_human_pct",
                                              "pct_effort_saved", "messages_exchanged", "resilience", "approvals",
                                              "audit")}, indent=2))
    print(json.dumps(metrics["governance"], indent=2))
    for name, lines in transcripts.items():
        print(f"\n--- {name}")
        print("\n".join(lines))
    return metrics


def _html(m: dict) -> str:
    colors = {"AUTO_RESOLVED": "#2E7D32", "PENDING_APPROVAL": "#1F5C99", "ROUTED_WITH_DIAGNOSIS": "#6A5ACD",
              "REJECTED_BY_POLICY": "#B26A00", "NEEDS_INFO": "#888888", "HUMAN_REVIEW": "#C62828"}
    n = m["cases"]
    bars = "".join(
        f"<div class='row'><span class='lbl'>{k.replace('_', ' ').title()}</span><div class='track'><div class='fill' "
        f"style='width:{100 * v / n:.1f}%;background:{colors.get(k, '#555')}'></div></div><span class='val'>{v} "
        f"({100 * v / n:.0f}%)</span></div>" for k, v in sorted(m["by_status"].items(), key=lambda kv: -kv[1]))
    team = "".join(f"<tr><td><b>{a}</b></td><td>{JOBS.get(a, '')}</td><td>{m['messages_by_agent'].get(a, 0)}</td></tr>"
                   for a in m["agent_names"])
    r, ap, g = m["resilience"], m["approvals"], m["governance"]
    probs = "".join(f"<tr><td>{p['theme']}</td><td>{p['category']}</td><td>{p['cases']}</td>"
                    f"<td>{p['still_handled_by_people_pct']}%</td><td>{p['recommendation']}</td></tr>" for p in m["problems"])
    tr = "".join(f"<h3>{html.escape(k)}</h3><pre>{html.escape(chr(10).join(v))}</pre>" for k, v in m["transcripts"].items())
    gr = g["review"]
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>CaseFlow agent team</title><style>
body{{font-family:Calibri,Segoe UI,Arial,sans-serif;color:#1A1A2E;max-width:1100px;margin:32px auto;padding:0 16px}}
h1{{color:#1F5C99;margin-bottom:4px}} h2{{color:#1F5C99;border-bottom:2px solid #1F5C99;padding-bottom:4px;margin-top:32px}}
h3{{color:#1A1A2E;font-size:15px;margin-bottom:4px}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}} .kpi{{border:1px solid #ddd;border-radius:8px;padding:14px}}
.kpi b{{font-size:28px;color:#1F5C99;display:block}} .kpi span{{color:#555;font-size:13px}}
.row{{display:flex;align-items:center;gap:10px;margin:6px 0}} .lbl{{width:190px;font-size:14px}}
.track{{flex:1;background:#eee;border-radius:4px;height:16px}} .fill{{height:16px;border-radius:4px}} .val{{width:90px;font-size:13px;color:#555}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{border:1px solid #ddd;padding:6px;text-align:left;vertical-align:top}}
th{{background:#f3f6fa}} pre{{background:#0f1729;color:#d6e2ff;padding:12px;border-radius:8px;font-size:11.5px;overflow-x:auto}}
.note{{color:#888;font-size:12px}}</style></head><body>
<h1>CaseFlow agent team: {m['agents']} agents working together</h1>
<p class='note'>Synthetic data. {n} cases written with wording the triage model never saw; 10% of Salesforce actions were made to fail on purpose.</p>
<div class='kpis'>
<div class='kpi'><b>{m['closed_without_human_pct']}%</b><span>closed with no human touch</span></div>
<div class='kpi'><b>{m['pct_effort_saved']}%</b><span>manual handling effort saved (assumed minutes)</span></div>
<div class='kpi'><b>{m['messages_exchanged']}</b><span>messages between agents ({m['avg_messages_per_case']} per case)</span></div>
<div class='kpi'><b>{r['retries']}</b><span>failed Salesforce actions recovered by the Monitor agent</span></div></div>
<h2>The team</h2><table><tr><th>Agent</th><th>Its job</th><th>Messages sent (case stream)</th></tr>{team}</table>
<p class='note'>Governance, Problem and Audit mostly listen during the case stream; their work is shown in the sections below.</p>
<h2>Where every case went</h2>{bars}
<h2>Resilience and safety</h2><ul>
<li>Failures injected: {r['failures_injected']}. Monitor retried {r['retries']} times with backoff; {r['dead_letters']} could not be fixed automatically and went to a person (dead letter).</li>
<li>Every access change double-checked in Salesforce: {r['reconciliation']}.</li>
<li>Approvals: {ap['requested']} requested, {ap['approved']} approved, {ap['denied']} denied. Intruder approval blocked: {'✅' if ap['intruder_blocked'] else '❌'}.</li>
<li>Audit agent wrote {m['audit']['entries']} hash-chained entries; chain valid: {'✅' if m['audit']['chain_valid'] else '❌'}.</li></ul>
<h2>Access governance through the agents (500 users)</h2>
<p>Managers reviewed <b>{gr['lines_sent_to_managers']}</b> flagged lines instead of {gr['assignments_in_org']} ({gr['review_lines_reduced_pct']}% fewer).
{gr['revoked']} grants revoked, {gr['frozen']} inactive users frozen, {gr['kept']} re-certified, {gr['escalated']} escalated.
{g['role_changes']} role changes removed {g['access_removed']} stale grants and added {g['baseline_added']} new-role bundles.
After: inactive users {g['rescan_after']['inactive_users']}, ineligible access {g['rescan_after']['ineligible_access']}.
Monitor retried {g['retries']} failed changes; dead letters {g['dead_letters']}.</p>
<h2>Problem agent: recurring issues and what to automate next</h2>
<table><tr><th>Theme</th><th>Category</th><th>Cases</th><th>Still handled by people</th><th>Recommendation</th></tr>{probs}</table>
<h2>Agent conversations</h2>{tr}
</body></html>"""


if __name__ == "__main__":
    main()
