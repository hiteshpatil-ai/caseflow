"""End-to-end demo: train, evaluate on held-out wording, replay a case stream, simulate approvers,
prove the guardrails and audit chain, and write a results report (reports/report.html + metrics.json).

Run:  python scripts/run_demo.py
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: E402

from caseflow.audit import AuditLog  # noqa: E402
from caseflow.data import CATEGORIES, build_directory, generate_cases  # noqa: E402
from caseflow.factory import build, build_governance, train_model  # noqa: E402
from caseflow.data import ROLES  # noqa: E402
from caseflow.orchestrator import Case, GuardrailViolation  # noqa: E402

# Assumed manual handling minutes per case type, and minutes saved per outcome. Edit to your team's numbers.
MANUAL_MIN = {"access_request": 12, "login_issue": 8, "how_to": 6, "record_visibility": 20,
              "incident": 10, "offboarding": 15}
SAVED_BY_OUTCOME = {"AUTO_RESOLVED": 1.0, "PENDING_APPROVAL": 0.7, "ROUTED_WITH_DIAGNOSIS": 0.3,
                    "REJECTED_BY_POLICY": 0.8, "NEEDS_INFO": 0.3, "HUMAN_REVIEW": 0.0}


def main(n_eval: int = 400, n_replay: int = 300) -> dict:
    reports = ROOT / "reports"
    logs = ROOT / "logs"
    shutil.rmtree(logs, ignore_errors=True)
    reports.mkdir(exist_ok=True)

    # 1. Train on training phrasings, evaluate on held-out phrasings ---------------------------
    print("Training triage model ...")
    model = train_model()
    directory = build_directory()
    test = generate_cases(n_eval, split=1, seed=99, directory=directory)
    preds = [model.predict(c.subject, c.description) for c in test]
    y_true = [c.label for c in test]
    y_pred = [p.category for p in preds]
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    confident = [(t, p) for t, p in zip(y_true, preds) if not model.needs_human(p)]
    coverage = len(confident) / len(preds)
    acc_conf = sum(t == p.category for t, p in confident) / max(1, len(confident))
    print(f"Held-out accuracy {acc:.3f} | macro-F1 {macro_f1:.3f} | "
          f"coverage at threshold {coverage:.3f} | accuracy on automated {acc_conf:.3f}")
    cls_report = classification_report(y_true, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CATEGORIES).tolist()

    # 2. Replay a live-like case stream through the agents -----------------------------------
    orch = build(live=False, audit_path=logs / "audit.jsonl")
    stream = generate_cases(n_replay, split=1, seed=2026, directory=orch.sf.users,
                            eligibility=orch.policy.eligibility)
    outcomes = []
    for c in stream:
        out = orch.handle(Case(c.case_id, c.subject, c.description, c.requester_email))
        outcomes.append((c, out))

    # 3. Simulate approvers (85% approve) and test guardrails ---------------------------------
    rnd = random.Random(5)
    approved = denied = 0
    for ap in list(orch.approvals.items.values()):
        decision = rnd.random() < 0.85
        for approver in ap.approvers:
            orch.decide(ap.approval_id, approver, decision)
            if not decision:
                break
        approved += ap.status == "APPROVED"
        denied += ap.status == "DENIED"

    guardrails = {}
    some = next(iter(orch.approvals.items.values()), None)
    try:
        if some:
            some.status = "PENDING"
            orch.decide(some.approval_id, "attacker@example.com", True)
        guardrails["unauthorised_approver_blocked"] = False
    except GuardrailViolation:
        guardrails["unauthorised_approver_blocked"] = True
        some.status = "APPROVED"
    try:
        orch.exec.run("TEST", "delete_user", [], user=None)
        guardrails["non_allowlisted_action_blocked"] = False
    except GuardrailViolation:
        guardrails["non_allowlisted_action_blocked"] = True
    first = stream[0]
    before = len(orch.sf.assignments)
    orch.exec.run(first.case_id, "post_comment", [], case_id=first.case_id, body="idempotency probe")
    r2 = orch.exec.run(first.case_id, "post_comment", [], case_id=first.case_id, body="idempotency probe")
    guardrails["duplicate_action_skipped"] = r2 == "skipped-duplicate"
    ok, n_entries = orch.audit.verify()
    guardrails["audit_chain_valid"] = ok
    tampered = logs / "audit_tampered.jsonl"
    lines = (logs / "audit.jsonl").read_text().splitlines()
    forged = json.loads(lines[10])
    forged["detail"]["forged"] = True  # simulate someone editing a past audit entry
    lines[10] = json.dumps(forged, sort_keys=True)
    tampered.write_text("\n".join(lines) + "\n")
    guardrails["tampering_detected"] = not AuditLog(tampered).verify()[0]

    # 4. Metrics -------------------------------------------------------------------------------
    status_counts = Counter(o.status for _, o in outcomes)
    n = len(outcomes)
    manual_total = sum(MANUAL_MIN[c.label] for c, _ in outcomes)
    saved = sum(MANUAL_MIN[c.label] * SAVED_BY_OUTCOME[o.status] for c, o in outcomes)
    no_human_touch = status_counts["AUTO_RESOLVED"] + status_counts["REJECTED_BY_POLICY"]
    routed_correct = sum(c.label == o.category for c, o in outcomes) / n
    kb_answers = sum(1 for _, o in outcomes if o.kb_article)
    metrics = {
        "triage_eval": {"held_out_cases": n_eval, "accuracy": round(acc, 3), "macro_f1": round(macro_f1, 3),
                        "coverage_at_threshold": round(coverage, 3),
                        "accuracy_on_automated": round(acc_conf, 3), "threshold": model.confidence_threshold},
        "replay": {"cases": n, "by_status": dict(status_counts),
                   "closed_without_human_pct": round(100 * no_human_touch / n, 1),
                   "auto_resolved_pct": round(100 * status_counts["AUTO_RESOLVED"] / n, 1),
                   "routing_accuracy": round(routed_correct, 3), "kb_cited_answers": kb_answers,
                   "approvals": {"requested": len(orch.approvals.items), "approved": approved, "denied": denied},
                   "psg_assignments_with_expiry": len(orch.sf.assignments),
                   "manual_minutes": manual_total, "minutes_saved": round(saved),
                   "pct_effort_saved": round(100 * saved / manual_total, 1),
                   "hours_saved_per_1000_cases": round(saved / n * 1000 / 60, 1)},
        "guardrails": guardrails, "audit_entries": n_entries,
        "per_class": {k: {m: round(v, 3) for m, v in cls_report[k].items()} for k in CATEGORIES},
        "confusion_matrix": {"labels": CATEGORIES, "matrix": cm},
    }
    metrics["governance"] = run_governance(logs, reports)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))
    examples = _examples(outcomes)
    (reports / "report.html").write_text(_html(metrics, examples))
    print(json.dumps(metrics["replay"], indent=2))
    print(json.dumps(guardrails, indent=2))
    print(json.dumps({k: metrics["governance"][k] for k in ("review", "before", "rescan_after")}, indent=2))
    print(json.dumps({k: v for k, v in metrics["governance"]["movers"].items() if k != "example"}))
    return metrics


def run_governance(logs: Path, reports: Path) -> dict:
    """Quarterly access review on a 500-user org, then 40 role changes, then a re-scan."""
    gov = build_governance(500, audit_path=logs / "governance_audit.jsonl")
    rnd = random.Random(8)
    camp = gov.scan("REVIEW-2026-Q4")
    before = gov.summary(camp)
    for f in camp.findings:
        if rnd.random() < 0.80:                              # 80% of lines reviewed before the deadline
            keep = rnd.random() < (0.6 if f.recommendation == "RECERTIFY" else 0.15)
            gov.decide(camp, f.finding_id, f.manager_email, keep)
    try:
        gov.decide(camp, camp.findings[0].finding_id, "not.the.manager@example.com", True)
        blocked = False
    except PermissionError:
        blocked = True
    review = gov.close(camp)
    evidence = gov.export_evidence(camp, reports / "access_review_evidence.csv")

    movers = []
    users = [u for u in gov.sf.all_users() if not u.frozen]
    for u in rnd.sample(users, 40):
        new_role = rnd.choice([r for r in ROLES if r != u.role])
        movers.append(gov.role_change(u.email, new_role))
    rescan = gov.summary(gov.scan("RESCAN"))
    ok, entries = gov.audit.verify()
    return {
        "org_users": 500, "review": review, "wrong_reviewer_blocked": blocked,
        "evidence_file": evidence.name,
        "movers": {"role_changes": len(movers), "access_removed": sum(len(m["removed"]) for m in movers),
                   "baseline_added": sum(len(m["added"]) for m in movers),
                   "example": movers[0]},
        "rescan_after": {"inactive_users": rescan["inactive_users"], "ineligible_access": rescan["ineligible_access"],
                         "high_risk_recertifications": rescan["high_risk_recertifications"]},
        "before": {"inactive_users": before["inactive_users"], "ineligible_access": before["ineligible_access"],
                   "high_risk_recertifications": before["high_risk_recertifications"]},
        "audit_chain_valid": ok, "audit_entries": entries,
    }


def _examples(outcomes):
    picked, seen = [], set()
    for c, o in outcomes:
        if o.status not in seen:
            seen.add(o.status)
            picked.append({"case": c.description, "category": o.category, "confidence": round(o.confidence, 2),
                           "status": o.status, "summary": o.summary, "actions": " → ".join(o.actions)})
    return picked


def _gov_html(g):
    r, b, a, mv = g["review"], g["before"], g["rescan_after"], g["movers"]
    rows = "".join(f"<tr><td>{k.replace('_', ' ').title()}</td><td>{b[k]}</td><td>{a[k]}</td></tr>" for k in b)
    ex = mv["example"]
    return f"""<h2>Quarterly access review (synthetic org of {g['org_users']} users)</h2>
<div class='kpis'>
<div class='kpi'><b>{r['review_lines_reduced_pct']}%</b><span>fewer lines for managers to review ({r['lines_sent_to_managers']} flagged out of {r['assignments_in_org']} assignments)</span></div>
<div class='kpi'><b>{r['revoked']}</b><span>access grants revoked ({r['revoked_by_deadline_policy']} high-risk by deadline policy)</span></div>
<div class='kpi'><b>{r['frozen']}</b><span>inactive users frozen</span></div>
<div class='kpi'><b>{r['managers']}</b><span>managers, each shown only their own team</span></div></div>
<p>{r['kept']} lines re-certified as still needed, {r['escalated']} escalated to the access owner. Wrong reviewer blocked: {'✅' if g['wrong_reviewer_blocked'] else '❌'}. Evidence exported to <code>{g['evidence_file']}</code> for audit.</p>
<h2>Role changes (movers)</h2>
<p>{mv['role_changes']} role changes processed: <b>{mv['access_removed']}</b> no-longer-eligible grants removed, {mv['baseline_added']} new-role baseline bundles added. Example: {ex['user']} moved from {ex['from']} to {ex['to']}, removed {', '.join(ex['removed']) or 'nothing'}, added {', '.join(ex['added']) or 'nothing'}.</p>
<h2>Org health before and after</h2>
<table><tr><th>Finding</th><th>Before review</th><th>After review and role changes</th></tr>{rows}</table>
<p class='note'>What remains after the review: lines managers chose to keep, lines escalated to the access owner, and high-risk access re-certified this quarter (by design it comes back for review every quarter).</p>
<p class='note'>Governance audit: {g['audit_entries']} hash-chained entries, chain valid: {'✅' if g['audit_chain_valid'] else '❌'}.</p>"""


def _bar(label, value, total, color="#1F5C99"):
    pct = 0 if total == 0 else 100 * value / total
    return (f"<div class='row'><span class='lbl'>{label}</span><div class='track'>"
            f"<div class='fill' style='width:{pct:.1f}%;background:{color}'></div></div>"
            f"<span class='val'>{value} ({pct:.0f}%)</span></div>")


def _html(m, examples):
    r, t, g = m["replay"], m["triage_eval"], m["guardrails"]
    colors = {"AUTO_RESOLVED": "#2E7D32", "PENDING_APPROVAL": "#1F5C99", "ROUTED_WITH_DIAGNOSIS": "#6A5ACD",
              "REJECTED_BY_POLICY": "#B26A00", "NEEDS_INFO": "#888888", "HUMAN_REVIEW": "#C62828"}
    bars = "".join(_bar(k.replace("_", " ").title(), v, r["cases"], colors.get(k, "#555"))
                   for k, v in sorted(r["by_status"].items(), key=lambda kv: -kv[1]))
    per_class = "".join(f"<tr><td>{k}</td><td>{v['precision']:.2f}</td><td>{v['recall']:.2f}</td>"
                        f"<td>{v['f1-score']:.2f}</td><td>{int(v['support'])}</td></tr>"
                        for k, v in m["per_class"].items())
    guard = "".join(f"<li>{'✅' if ok else '❌'} {k.replace('_', ' ')}</li>" for k, ok in g.items())
    ex = "".join(f"<tr><td>{e['case']}</td><td>{e['category']}<br><small>{e['confidence']}</small></td>"
                 f"<td><b>{e['status'].replace('_', ' ').title()}</b><br>{e['summary']}</td>"
                 f"<td><small>{e['actions']}</small></td></tr>" for e in examples)
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>CaseFlow results</title><style>
body{{font-family:Calibri,Segoe UI,Arial,sans-serif;color:#1A1A2E;max-width:1000px;margin:32px auto;padding:0 16px}}
h1{{color:#1F5C99;margin-bottom:4px}} h2{{color:#1F5C99;border-bottom:2px solid #1F5C99;padding-bottom:4px;margin-top:32px}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}} .kpi{{border:1px solid #ddd;border-radius:8px;padding:14px}}
.kpi b{{font-size:28px;color:#1F5C99;display:block}} .kpi span{{color:#555;font-size:13px}}
.row{{display:flex;align-items:center;gap:10px;margin:6px 0}} .lbl{{width:190px;font-size:14px}}
.track{{flex:1;background:#eee;border-radius:4px;height:16px}} .fill{{height:16px;border-radius:4px}} .val{{width:90px;font-size:13px;color:#555}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{border:1px solid #ddd;padding:6px;vertical-align:top;text-align:left}}
th{{background:#f3f6fa}} .note{{color:#888;font-size:12px}}</style></head><body>
<h1>CaseFlow: Tier 0/1 IT and Access Case Automation</h1>
<p class='note'>Synthetic demo data. Replay of {r['cases']} cases written with wording the model never saw in training.</p>
<div class='kpis'>
<div class='kpi'><b>{r['closed_without_human_pct']}%</b><span>closed with no human touch (resolved or policy-declined)</span></div>
<div class='kpi'><b>{r['pct_effort_saved']}%</b><span>of manual handling effort saved (assumed minutes)</span></div>
<div class='kpi'><b>{t['accuracy_on_automated']*100:.1f}%</b><span>triage accuracy on cases it automated</span></div>
<div class='kpi'><b>{r['hours_saved_per_1000_cases']}h</b><span>saved per 1,000 cases</span></div></div>
<h2>Where every case went</h2>{bars}
<p class='note'>Approvals: {r['approvals']['requested']} requested, {r['approvals']['approved']} approved, {r['approvals']['denied']} denied (simulated approvers). {r['psg_assignments_with_expiry']} permission set group assignments created, all with an expiry date.</p>
<h2>Triage model on held-out wording</h2>
<p>Accuracy <b>{t['accuracy']:.3f}</b>, macro-F1 <b>{t['macro_f1']:.3f}</b>. At confidence threshold {t['threshold']}, the model automates <b>{t['coverage_at_threshold']*100:.1f}%</b> of cases and is correct on <b>{t['accuracy_on_automated']*100:.1f}%</b> of those; the rest go to a person.</p>
<table><tr><th>Category</th><th>Precision</th><th>Recall</th><th>F1</th><th>Cases</th></tr>{per_class}</table>
<h2>Safety checks (run automatically)</h2><ul>{guard}</ul><p class='note'>{m['audit_entries']} hash-chained audit entries written.</p>
{_gov_html(m['governance'])}
<h2>Example cases</h2><table><tr><th>Case text</th><th>Triage</th><th>Outcome</th><th>Actions taken</th></tr>{ex}</table>
</body></html>"""


if __name__ == "__main__":
    main()
