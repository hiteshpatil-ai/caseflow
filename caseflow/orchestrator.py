"""Case orchestrator: routes each case to a specialist agent and executes only approved actions.

Flow for every case:
  1. TriageAgent (ML) classifies the case and gives a confidence.
  2. Low confidence  -> a person reviews it (no automation).
  3. Otherwise the matching specialist agent proposes actions.
  4. The ActionExecutor enforces guardrails (allow-list, idempotency, step limit, dry run)
     and writes every step to the tamper-evident audit log.
  5. Risky actions wait in the ApprovalQueue until every required approver says yes.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .audit import AuditLog
from .data import User
from .extract import extract_access_request, extract_person
from .policy import AccessPolicy
from .retrieval import HybridRetriever
from .salesforce import SalesforceAdapter
from .triage import CaseTriageModel

ALLOWED_ACTIONS = {"assign_psg", "revoke_psg", "reset_password", "freeze_user", "post_comment", "update_case"}
MAX_STEPS = 8
# Categories whose actions are hard to undo need a higher confidence before any automation.
HIGH_IMPACT = {"offboarding": 0.85, "access_request": 0.70}


@dataclass
class Case:
    case_id: str
    subject: str
    description: str
    requester_email: str


@dataclass
class Outcome:
    case_id: str
    category: str
    confidence: float
    status: str  # AUTO_RESOLVED | PENDING_APPROVAL | ROUTED_WITH_DIAGNOSIS | NEEDS_INFO | REJECTED_BY_POLICY | HUMAN_REVIEW
    summary: str
    actions: list[str] = field(default_factory=list)
    approval_id: str | None = None
    kb_article: str | None = None


class GuardrailViolation(Exception):
    pass


class ActionExecutor:
    def __init__(self, sf: SalesforceAdapter, audit: AuditLog, dry_run: bool = False):
        self.sf, self.audit, self.dry_run = sf, audit, dry_run
        self._done: set[str] = set()

    def run(self, cid: str, action: str, steps: list[str], **kwargs) -> str:
        if action not in ALLOWED_ACTIONS:
            self.audit.write(cid, "executor", "blocked_action", {"action": action})
            raise GuardrailViolation(f"Action '{action}' is not on the allow-list")
        if len(steps) >= MAX_STEPS:
            raise GuardrailViolation("Step limit reached, stopping to avoid a loop")
        key_src = {k: (v.email if isinstance(v, User) else v) for k, v in kwargs.items()}
        key = hashlib.sha256(json.dumps([cid, action, key_src], sort_keys=True, default=str).encode()).hexdigest()
        if key in self._done:
            self.audit.write(cid, "executor", "duplicate_skipped", {"action": action})
            return "skipped-duplicate"
        result = "dry-run" if self.dry_run else getattr(self.sf, action)(**kwargs)
        self._done.add(key)
        steps.append(action)
        self.audit.write(cid, "executor", action, {"params": key_src, "result": result})
        return result


@dataclass
class PendingApproval:
    approval_id: str
    case_id: str
    target_email: str
    psg: str
    days: int
    approvers: list[str]
    approved_by: list[str] = field(default_factory=list)
    status: str = "PENDING"


class ApprovalQueue:
    def __init__(self):
        self.items: dict[str, PendingApproval] = {}

    def add(self, p: PendingApproval) -> None:
        self.items[p.approval_id] = p

    def pending(self) -> list[dict]:
        return [asdict(p) for p in self.items.values() if p.status == "PENDING"]


VISIBILITY_HINTS = [
    (r"field|column", "Field-level security: check the field's FLS on the user's profile and permission sets."),
    (r"read only|edit", "Edit blocked: check object Edit permission, record access level, approval locks and validation rules."),
    (r"insufficient|privileges|access error", "Record access: check object Read, then OWD, role hierarchy, sharing rules and manual shares."),
    (r"list view|fewer|disappeared|report", "Visibility differs between users: compare sharing (OWD, role, sharing rules) and restriction rules."),
    (r"shared|same team|owns", "Peer visibility: same role does not imply shared access. Check sharing rules or team/manual shares."),
]


class Orchestrator:
    def __init__(self, triage: CaseTriageModel, retriever: HybridRetriever, policy: AccessPolicy,
                 sf: SalesforceAdapter, audit: AuditLog, dry_run: bool = False):
        self.triage, self.retriever, self.policy = triage, retriever, policy
        self.sf, self.audit = sf, audit
        self.exec = ActionExecutor(sf, audit, dry_run)
        self.approvals = ApprovalQueue()
        self._incidents: list[tuple[str, str]] = []  # (case_id, text) of open incidents

    # ------------------------------------------------------------------ entry point
    def handle(self, case: Case) -> Outcome:
        text = f"{case.subject}. {case.description}"
        tri = self.triage.predict(case.subject, case.description)
        self.audit.write(case.case_id, "triage_agent", "classified", {
            "category": tri.category, "confidence": round(tri.confidence, 3),
            "runner_up": tri.runner_up, "runner_up_confidence": round(tri.runner_up_confidence, 3)})
        steps: list[str] = []
        if self.triage.needs_human(tri):
            self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="New", queue="IT_Service_Desk")
            return Outcome(case.case_id, tri.category, tri.confidence, "HUMAN_REVIEW",
                           f"Low confidence ({tri.confidence:.2f}); sent to the service desk for a person to triage.", steps)
        if tri.category in HIGH_IMPACT and tri.confidence < HIGH_IMPACT[tri.category]:
            self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="New", queue="IT_Service_Desk")
            return Outcome(case.case_id, tri.category, tri.confidence, "HUMAN_REVIEW",
                           f"High-impact category needs confidence >= {HIGH_IMPACT[tri.category]}; sent to a person.", steps)
        handler = getattr(self, f"_{tri.category}")
        out = handler(case, text, steps)
        out.category, out.confidence = tri.category, tri.confidence
        self.audit.write(case.case_id, "orchestrator", "outcome", {"status": out.status, "summary": out.summary})
        return out

    # ------------------------------------------------------------------ specialist agents
    def _access_request(self, case: Case, text: str, steps: list[str]) -> Outcome:
        requester = self.sf.get_user(case.requester_email)
        if requester is None:
            self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="New", queue="IT_Service_Desk")
            return Outcome(case.case_id, "", 0, "HUMAN_REVIEW", "Requester not found in the directory.", steps)
        req = extract_access_request(text, case.requester_email, getattr(self.sf, "users", {}) or {})
        target = self.sf.get_user(req.target_email) if req.target_email else None
        decision = self.policy.evaluate(req, requester, target)
        self.audit.write(case.case_id, "access_agent", "policy_decision",
                         {"request": asdict(req), "decision": asdict(decision)})
        why = " ".join(decision.reasons)
        if decision.outcome == "NEEDS_INFO":
            self.exec.run(case.case_id, "post_comment", steps, case_id=case.case_id,
                          body=f"Thanks for the request. We need a little more detail: {why}.")
            self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="Waiting on Requester")
            return Outcome(case.case_id, "", 0, "NEEDS_INFO", why, steps)
        if decision.outcome == "REJECT":
            self.exec.run(case.case_id, "post_comment", steps, case_id=case.case_id,
                          body=f"This request can't be granted automatically: {why}")
            self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="Closed - Not Eligible")
            return Outcome(case.case_id, "", 0, "REJECTED_BY_POLICY", why, steps)
        if decision.outcome == "GRANT":
            self.exec.run(case.case_id, "assign_psg", steps, user=target, psg_api_name=req.psg_api_name,
                          days=decision.duration_days)
            self.exec.run(case.case_id, "post_comment", steps, case_id=case.case_id,
                          body=f"{req.psg_api_name} granted to {target.email} for {decision.duration_days} days. "
                               f"It will be removed automatically on expiry. {why}")
            self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="Closed - Resolved")
            return Outcome(case.case_id, "", 0, "AUTO_RESOLVED",
                           f"Granted {req.psg_api_name} for {decision.duration_days} days (pre-approved low risk).", steps)
        approval_id = f"APR-{len(self.approvals.items) + 1:05d}"
        self.approvals.add(PendingApproval(approval_id, case.case_id, target.email, req.psg_api_name,
                                           decision.duration_days, decision.approvers))
        self.exec.run(case.case_id, "post_comment", steps, case_id=case.case_id,
                      body=f"Request validated against policy. Waiting for approval ({approval_id}). {why}")
        self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="Pending Approval")
        return Outcome(case.case_id, "", 0, "PENDING_APPROVAL",
                       f"{req.psg_api_name} for {target.email}, {decision.duration_days} days, "
                       f"{decision.risk} risk, approvers: {', '.join(decision.approvers)}", steps, approval_id)

    def _login_issue(self, case: Case, text: str, steps: list[str]) -> Outcome:
        user = self.sf.get_user(case.requester_email)
        hit = self.retriever.answer(text)
        kb = f" See {hit.article_id}: {hit.title}." if hit else ""
        if user is None or not user.active or user.frozen or re.search(r"frozen", text, re.I):
            self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="New",
                          queue="IT_Security", priority="High")
            return Outcome(case.case_id, "", 0, "ROUTED_WITH_DIAGNOSIS",
                           "Account frozen or inactive: security must review before any reset.", steps,
                           kb_article=hit.article_id if hit else None)
        if re.search(r"\bmfa\b|authenticator|verification|phone", text, re.I):
            self.exec.run(case.case_id, "post_comment", steps, case_id=case.case_id,
                          body=f"An IT engineer will disconnect your old verification method shortly.{kb}")
            self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="New", queue="IT_Service_Desk")
            return Outcome(case.case_id, "", 0, "ROUTED_WITH_DIAGNOSIS",
                           "MFA device change: needs an engineer to disconnect the old method.", steps,
                           kb_article=hit.article_id if hit else None)
        self.exec.run(case.case_id, "reset_password", steps, user=user)
        self.exec.run(case.case_id, "post_comment", steps, case_id=case.case_id,
                      body=f"A password reset link has been sent to {user.email}; it also unlocks the account.{kb}")
        self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="Closed - Resolved")
        return Outcome(case.case_id, "", 0, "AUTO_RESOLVED", "Password reset sent (unlocks account).", steps,
                       kb_article=hit.article_id if hit else None)

    def _how_to(self, case: Case, text: str, steps: list[str]) -> Outcome:
        hit = self.retriever.answer(text)
        if hit is None:
            self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="New", queue="IT_Service_Desk")
            return Outcome(case.case_id, "", 0, "HUMAN_REVIEW", "No knowledge article strong enough; abstained.", steps)
        self.exec.run(case.case_id, "post_comment", steps, case_id=case.case_id,
                      body=f"{hit.body}\n\nSource: {hit.article_id} ({hit.title}). Reply if this didn't solve it.")
        self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="Closed - Resolved")
        return Outcome(case.case_id, "", 0, "AUTO_RESOLVED", f"Answered from {hit.article_id}: {hit.title}", steps,
                       kb_article=hit.article_id)

    def _record_visibility(self, case: Case, text: str, steps: list[str]) -> Outcome:
        checks = [hint for pat, hint in VISIBILITY_HINTS if re.search(pat, text, re.I)] or [VISIBILITY_HINTS[2][1]]
        user = self.sf.get_user(case.requester_email)
        context = f"User role: {user.role}; groups: {', '.join(user.psgs) or 'none'}." if user else ""
        note = "Access diagnosis prepared by agent:\n- " + "\n- ".join(checks) + f"\n{context}"
        self.exec.run(case.case_id, "post_comment", steps, case_id=case.case_id, body=note)
        self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="New", queue="Access_Engineering")
        return Outcome(case.case_id, "", 0, "ROUTED_WITH_DIAGNOSIS",
                       f"{len(checks)} targeted checks attached for the access engineer.", steps)

    def _incident(self, case: Case, text: str, steps: list[str]) -> Outcome:
        wide = re.search(r"whole team|everyone|multiple users|all users|affects the team|nightly|integration|sync|api|middleware|erp", text, re.I)
        priority = "High" if wide else "Medium"
        dup_of = None
        if self._incidents:
            vec = TfidfVectorizer().fit([t for _, t in self._incidents] + [text])
            sims = cosine_similarity(vec.transform([text]), vec.transform([t for _, t in self._incidents]))[0]
            if sims.max() >= 0.55:
                dup_of = self._incidents[int(sims.argmax())][0]
        self._incidents = (self._incidents + [(case.case_id, text)])[-50:]
        body = f"Possible duplicate of {dup_of}; linked for the incident owner." if dup_of else "New incident logged."
        self.exec.run(case.case_id, "post_comment", steps, case_id=case.case_id, body=body)
        self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="New",
                      queue="Platform_Incidents", priority=priority)
        return Outcome(case.case_id, "", 0, "ROUTED_WITH_DIAGNOSIS",
                       f"Priority {priority}" + (f", duplicate of {dup_of}" if dup_of else ""), steps)

    def _offboarding(self, case: Case, text: str, steps: list[str]) -> Outcome:
        email = extract_person(text, case.requester_email, getattr(self.sf, "users", {}) or {})
        user = self.sf.get_user(email) if email and email != case.requester_email else None
        if user is None:
            self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="Waiting on Requester")
            return Outcome(case.case_id, "", 0, "NEEDS_INFO", "Could not identify the leaver.", steps)
        if not user.frozen:
            self.exec.run(case.case_id, "freeze_user", steps, user=user)
        checklist = ("Leaver checklist: user frozen now. Before deactivation: reassign owned records and queues, "
                     "check default lead/case owner settings, approval steps and integrations running as this user.")
        self.exec.run(case.case_id, "post_comment", steps, case_id=case.case_id, body=checklist)
        approval_id = f"APR-{len(self.approvals.items) + 1:05d}"
        self.approvals.add(PendingApproval(approval_id, case.case_id, user.email, "DEACTIVATE", 0,
                                           [user.manager_email]))
        self.exec.run(case.case_id, "update_case", steps, case_id=case.case_id, status="Pending Approval")
        return Outcome(case.case_id, "", 0, "PENDING_APPROVAL",
                       f"{user.email} frozen immediately; deactivation awaits manager confirmation.", steps, approval_id)

    # ------------------------------------------------------------------ human-in-the-loop
    def decide(self, approval_id: str, approver: str, approve: bool) -> PendingApproval:
        p = self.approvals.items[approval_id]
        if p.status != "PENDING":
            return p
        if approver not in p.approvers:
            self.audit.write(p.case_id, approver, "approval_rejected_unauthorised", {"approval_id": approval_id})
            raise GuardrailViolation(f"{approver} is not an approver for {approval_id}")
        self.audit.write(p.case_id, approver, "approval_decision", {"approval_id": approval_id, "approve": approve})
        steps: list[str] = []
        if not approve:
            p.status = "DENIED"
            self.exec.run(p.case_id, "update_case", steps, case_id=p.case_id, status="Closed - Denied")
            return p
        if approver not in p.approved_by:
            p.approved_by.append(approver)
        if set(p.approvers) <= set(p.approved_by):
            p.status = "APPROVED"
            target = self.sf.get_user(p.target_email)
            if p.psg != "DEACTIVATE":
                self.exec.run(p.case_id, "assign_psg", steps, user=target, psg_api_name=p.psg, days=p.days)
            self.exec.run(p.case_id, "update_case", steps, case_id=p.case_id, status="Closed - Resolved")
        return p
