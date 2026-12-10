"""Access policy engine.

The model never decides who gets access. It only extracts the request. This deterministic
engine decides, using rules an admin maintains (role eligibility, risk tier, approval chain,
maximum duration, separation of duties).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .data import User
from .extract import AccessRequest


@dataclass
class PolicyDecision:
    outcome: str                      # GRANT | NEEDS_APPROVAL | REJECT | NEEDS_INFO
    reasons: list[str] = field(default_factory=list)
    approvers: list[str] = field(default_factory=list)
    duration_days: int | None = None
    risk: str | None = None


class AccessPolicy:
    def __init__(self, path: Path):
        cfg = json.loads(Path(path).read_text())
        self.default_days = cfg["default_duration_days"]
        self.psgs = cfg["permission_set_groups"]
        self.eligibility = cfg["role_eligibility"]
        self.owners = cfg["access_owners"]
        self.baseline = cfg["role_baseline"]
        self.review = cfg["review"]

    def risk(self, psg: str) -> str:
        return self.psgs.get(psg, {}).get("risk", "high")   # unknown bundles are treated as high risk

    def eligible(self, role: str, psg: str) -> bool:
        return psg in self.eligibility.get(role, [])

    def evaluate(self, req: AccessRequest, requester: User, target: User | None) -> PolicyDecision:
        if req.psg_api_name is None:
            return PolicyDecision("NEEDS_INFO", ["Could not identify a permission set group from the catalog"])
        if target is None:
            return PolicyDecision("NEEDS_INFO", ["Could not identify which user the access is for"])
        if not target.active or target.frozen:
            return PolicyDecision("REJECT", [f"{target.email} is inactive or frozen"])

        rule = self.psgs[req.psg_api_name]
        reasons: list[str] = []

        if req.psg_api_name not in self.eligibility.get(target.role, []):
            return PolicyDecision("REJECT", [
                f"{req.psg_api_name} is not eligible for role '{target.role}'",
                f"Eligible bundles: {', '.join(self.eligibility.get(target.role, []))}",
                "An exception needs a manual review by the access owner"], risk=rule["risk"])

        if req.psg_api_name in target.psgs:
            return PolicyDecision("REJECT", [f"{target.email} already has {req.psg_api_name}"], risk=rule["risk"])

        days = req.duration_days or self.default_days
        if req.duration_days is None:
            reasons.append(f"No duration given, policy default of {days} days applied")
        if days > rule["max_days"]:
            reasons.append(f"Requested {days} days capped to policy maximum of {rule['max_days']}")
            days = rule["max_days"]

        approvers: list[str] = []
        if rule["approval"] in ("manager", "manager_and_owner"):
            approvers.append(target.manager_email)
        if rule["approval"] == "manager_and_owner":
            approvers.append(self.owners[req.psg_api_name])

        # Separation of duties: nobody approves their own request.
        if requester.email in approvers:
            reasons.append("Requester is also an approver; routed to the alternate approver (SoD)")
            approvers = ["it-access-owner@example.com" if a == requester.email else a for a in approvers]
            approvers = list(dict.fromkeys(approvers))

        if not approvers:
            reasons.append(f"{req.psg_api_name} is pre-approved low-risk access")
            return PolicyDecision("GRANT", reasons, [], days, rule["risk"])
        reasons.append(f"{rule['risk'].title()}-risk access requires approval from: {', '.join(approvers)}")
        return PolicyDecision("NEEDS_APPROVAL", reasons, approvers, days, rule["risk"])
