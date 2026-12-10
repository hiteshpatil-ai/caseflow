"""Access governance: org health scan, manager access reviews, and role changes (movers).

Org health scan     finds inactive users, access the role is not eligible for (drift), and high-risk access
                    that needs re-certification.
Access review       sends each manager only the flagged lines for their team (not every assignment),
                    records each decision, revokes what is rejected, escalates what is never reviewed,
                    and exports evidence for SOX.
Role change         when a user's role changes, removes access the new role is not eligible for and adds
                    the new role's baseline bundle, all through the same guarded executor and audit log.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .audit import AuditLog
from .data import User
from .orchestrator import ActionExecutor
from .policy import AccessPolicy


@dataclass
class Finding:
    finding_id: str
    user_email: str
    manager_email: str
    issue: str            # INACTIVE_USER | INELIGIBLE_ACCESS | HIGH_RISK_RECERTIFY
    psg: str | None
    detail: str
    recommendation: str   # FREEZE | REVOKE | RECERTIFY
    risk: str
    decision: str | None = None       # KEEP | REVOKE | FREEZE | ESCALATED
    decided_by: str | None = None
    result: str | None = None


@dataclass
class ReviewCampaign:
    campaign_id: str
    started: str
    findings: list[Finding] = field(default_factory=list)
    total_assignments_in_org: int = 0

    def by_manager(self) -> dict[str, list[Finding]]:
        out: dict[str, list[Finding]] = defaultdict(list)
        for f in self.findings:
            out[f.manager_email].append(f)
        return out


class Governance:
    def __init__(self, sf, policy: AccessPolicy, audit: AuditLog, executor: ActionExecutor):
        self.sf, self.policy, self.audit, self.exec = sf, policy, audit, executor

    # ------------------------------------------------------------------ org health scan
    def scan(self, campaign_id: str = "REVIEW-Q1") -> ReviewCampaign:
        users = self.sf.all_users()
        camp = ReviewCampaign(campaign_id, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              total_assignments_in_org=sum(len(u.psgs) for u in users))
        inactive_days = self.policy.review["inactive_days"]
        n = 0
        for u in users:
            if u.frozen:
                continue   # already contained; deactivation is handled by the leaver/offboarding flow
            if u.last_login_days is None or u.last_login_days > inactive_days:
                n += 1
                seen = "never logged in" if u.last_login_days is None else f"last login {u.last_login_days} days ago"
                camp.findings.append(Finding(f"F{n:05d}", u.email, u.manager_email, "INACTIVE_USER", None,
                                             seen, "FREEZE", "medium"))
                continue   # freezing covers all of this user's access
            for psg in u.psgs:
                if not self.policy.eligible(u.role, psg):
                    n += 1
                    camp.findings.append(Finding(f"F{n:05d}", u.email, u.manager_email, "INELIGIBLE_ACCESS", psg,
                                                 f"{psg} is not eligible for role '{u.role}' (likely left over from a previous role)",
                                                 "REVOKE", self.policy.risk(psg)))
                elif self.policy.risk(psg) == "high" and self.policy.review["recertify_high_risk"]:
                    n += 1
                    camp.findings.append(Finding(f"F{n:05d}", u.email, u.manager_email, "HIGH_RISK_RECERTIFY", psg,
                                                 f"High-risk {psg} must be re-certified each quarter",
                                                 "RECERTIFY", "high"))
        self.audit.write(campaign_id, "governance", "scan_completed", {
            "users": len(users), "assignments": camp.total_assignments_in_org, "findings": len(camp.findings)})
        return camp

    # ------------------------------------------------------------------ manager decisions
    def decide(self, camp: ReviewCampaign, finding_id: str, manager: str, keep: bool) -> Finding:
        f = next(x for x in camp.findings if x.finding_id == finding_id)
        if manager != f.manager_email:
            self.audit.write(camp.campaign_id, manager, "review_rejected_unauthorised", {"finding": finding_id})
            raise PermissionError(f"{manager} is not the reviewer for {finding_id}")
        f.decided_by = manager
        user = self.sf.get_user(f.user_email)
        steps: list[str] = []
        if keep:
            f.decision, f.result = "KEEP", "certified"
        elif f.issue == "INACTIVE_USER":
            f.decision = "FREEZE"
            f.result = self.exec.run(camp.campaign_id, "freeze_user", steps, user=user)
        else:
            f.decision = "REVOKE"
            f.result = self.exec.run(camp.campaign_id, "revoke_psg", steps, user=user, psg_api_name=f.psg)
        self.audit.write(camp.campaign_id, manager, "review_decision", asdict(f))
        return f

    def close(self, camp: ReviewCampaign) -> dict:
        """Deadline passed: unreviewed high-risk access is revoked by policy; the rest is escalated."""
        for f in camp.findings:
            steps: list[str] = []          # step limit applies per finding, not per batch
            if f.decision is not None:
                continue
            f.decided_by = "policy:deadline"
            if f.risk == "high" and self.policy.review["unreviewed_high_risk_action"] == "revoke" and f.psg:
                f.decision = "REVOKE"
                f.result = self.exec.run(camp.campaign_id, "revoke_psg", steps,
                                         user=self.sf.get_user(f.user_email), psg_api_name=f.psg)
            else:
                f.decision, f.result = "ESCALATED", "sent to access owner"
            self.audit.write(camp.campaign_id, "governance", "deadline_action", asdict(f))
        return self.summary(camp)

    def summary(self, camp: ReviewCampaign) -> dict:
        count = lambda pred: sum(1 for f in camp.findings if pred(f))  # noqa: E731
        return {
            "assignments_in_org": camp.total_assignments_in_org,
            "lines_sent_to_managers": len(camp.findings),
            "review_lines_reduced_pct": round(100 * (1 - len(camp.findings) / max(1, camp.total_assignments_in_org)), 1),
            "inactive_users": count(lambda f: f.issue == "INACTIVE_USER"),
            "ineligible_access": count(lambda f: f.issue == "INELIGIBLE_ACCESS"),
            "high_risk_recertifications": count(lambda f: f.issue == "HIGH_RISK_RECERTIFY"),
            "revoked": count(lambda f: f.decision == "REVOKE"),
            "frozen": count(lambda f: f.decision == "FREEZE"),
            "kept": count(lambda f: f.decision == "KEEP"),
            "escalated": count(lambda f: f.decision == "ESCALATED"),
            "revoked_by_deadline_policy": count(lambda f: f.decided_by == "policy:deadline" and f.decision == "REVOKE"),
            "managers": len(camp.by_manager()),
        }

    def export_evidence(self, camp: ReviewCampaign, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(asdict(camp.findings[0]).keys()) + ["campaign_id"])
            w.writeheader()
            for f in camp.findings:
                w.writerow({**asdict(f), "campaign_id": camp.campaign_id})
        return path

    # ------------------------------------------------------------------ movers
    def role_change(self, user_email: str, new_role: str, source: str = "HR") -> dict:
        user = self.sf.get_user(user_email)
        if user is None or new_role not in self.policy.eligibility:
            raise ValueError("unknown user or role")
        old_role, steps = user.role, []
        ref = f"MOVER-{user.id}"
        removed = [p for p in list(user.psgs) if not self.policy.eligible(new_role, p)]
        for psg in removed:
            self.exec.run(ref, "revoke_psg", steps, user=user, psg_api_name=psg)
        user.role = new_role
        added = []
        baseline = self.policy.baseline[new_role]
        if baseline not in user.psgs:
            self.exec.run(ref, "assign_psg", steps, user=user, psg_api_name=baseline,
                          days=self.policy.psgs[baseline]["max_days"])
            added.append(baseline)
        kept = [p for p in user.psgs if p not in removed and p not in added]
        result = {"user": user_email, "from": old_role, "to": new_role, "removed": removed, "added": added,
                  "kept": kept, "source": source}
        self.audit.write(ref, source, "role_change", result)
        return result
