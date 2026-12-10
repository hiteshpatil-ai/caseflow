"""The CaseFlow agent team.

Fifteen agents, each owning one job, connected only through the message bus:

  Intake → Triage → (Access | Identity | Knowledge | Diagnosis | Incident) → Policy / Approval
  → Executor (the ONLY agent that changes Salesforce) → Monitor (retries, dead letters, reconciliation)
  Governance runs access reviews and role changes. Problem finds recurring issues. Audit hears everything.

Agent-to-agent requests carry `for` in the payload so the answer goes back to the agent that asked.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..audit import AuditLog
from ..extract import extract_access_request, extract_person
from ..governance import Governance
from ..orchestrator import ActionExecutor, GuardrailViolation, VISIBILITY_HINTS
from ..policy import AccessPolicy
from ..retrieval import HybridRetriever
from ..triage import CaseTriageModel
from .bus import Message, MessageBus
from .llm import LLMReasoner

RETRIABLE = ("UNABLE_TO_LOCK_ROW", "REQUEST_LIMIT_EXCEEDED", "SERVER_UNAVAILABLE", "TIMEOUT")
HIGH_IMPACT = {"offboarding": 0.85, "access_request": 0.70}


class Agent:
    name = "agent"
    topics: tuple[str, ...] = ()

    def __init__(self, team: "AgentTeam"):
        self.team = team
        for t in self.topics:
            team.bus.subscribe(t, self.handle)

    def handle(self, msg: Message) -> list[Message] | None:  # pragma: no cover - interface
        raise NotImplementedError

    # helpers
    def act(self, msg: Message, actions: list[dict], outcome: dict | None = None) -> list[Message]:
        out = [msg.reply("action.request", self.name, {"actions": actions, "attempt": 1})]
        if outcome:
            out.append(msg.reply("case.outcome", self.name, outcome))
        return out

    def to_human(self, msg: Message, reason: str, category: str = "", queue: str = "IT_Service_Desk",
                 status: str = "HUMAN_REVIEW") -> list[Message]:
        return [msg.reply("human.review", self.name, {"reason": reason, "queue": queue, "category": category,
                                                      "status": status})]


# ----------------------------------------------------------------------------------------------- intake / triage
class IntakeAgent(Agent):
    name, topics = "intake", ("case.new",)

    def handle(self, msg):
        p = msg.payload
        text = re.sub(r"\s+", " ", f"{p.get('subject', '')}. {p.get('description', '')}").strip()
        if not p.get("requester_email"):
            return self.to_human(msg, "No requester email on the case")
        return [msg.reply("case.received", self.name, {**p, "text": text})]


class TriageAgent(Agent):
    name, topics = "triage", ("case.received",)

    def handle(self, msg):
        p = msg.payload
        t = self.team.model.predict(p["subject"], p["description"])
        classified = msg.reply("case.classified", self.name, {"category": str(t.category), "text": p["text"]})
        threshold = max(self.team.model.confidence_threshold, HIGH_IMPACT.get(t.category, 0))
        info = {"category": str(t.category), "confidence": round(t.confidence, 3), "runner_up": str(t.runner_up)}
        if t.confidence >= threshold:
            return [classified, msg.reply(f"route.{t.category}", self.name, {**p, **info})]
        second = self.team.llm.classify(p["text"]) if self.team.llm.available else None
        if second and second["category"] == t.category and second["confidence"] >= 0.8:
            return [classified, msg.reply(f"route.{t.category}", self.name, {**p, **info, "llm_second_opinion": second})]
        why = f"model unsure ({t.confidence:.2f} for {t.category}, needs {threshold})"
        return [classified] + self.to_human(msg, why + ("; LLM disagreed or unsure" if second else ""), t.category)


# ----------------------------------------------------------------------------------------------- knowledge
class KnowledgeAgent(Agent):
    name, topics = "knowledge", ("route.how_to", "kb.query")

    def handle(self, msg):
        hit = self.team.retriever.answer(msg.payload["text"])
        if msg.topic == "kb.query":
            ans = {"article_id": hit.article_id, "title": hit.title, "body": hit.body} if hit else None
            return [msg.reply("kb.answer", self.name, {"for": msg.payload["for"], "answer": ans,
                                                       "context": msg.payload.get("context", {})})]
        if hit is None:
            return self.to_human(msg, "no knowledge article strong enough (abstained)", "how_to")
        cid = msg.case_id
        return self.act(msg, [
            {"action": "post_comment", "params": {"case_id": cid, "body": f"{hit.body}\n\nSource: {hit.article_id} ({hit.title})"}},
            {"action": "update_case", "params": {"case_id": cid, "status": "Closed - Resolved"}},
        ], {"status": "AUTO_RESOLVED", "category": "how_to", "summary": f"answered from {hit.article_id}",
            "kb_article": hit.article_id})


# ----------------------------------------------------------------------------------------------- policy / approval
class PolicyAgent(Agent):
    name, topics = "policy", ("policy.evaluate", "policy.eligible_bundles")

    def handle(self, msg):
        p, sf, pol = msg.payload, self.team.sf, self.team.policy
        if msg.topic == "policy.eligible_bundles":
            return [msg.reply("policy.answer", self.name, {"for": p["for"], "role": p["role"],
                                                          "eligible": pol.eligibility.get(p["role"], []),
                                                          "context": p.get("context", {})})]
        req = p["request"]
        from ..extract import AccessRequest
        decision = pol.evaluate(AccessRequest(**req), sf.get_user(p["requester_email"]),
                                sf.get_user(req["target_email"]) if req["target_email"] else None)
        return [msg.reply("policy.decision", self.name, {"for": p["for"], "request": req,
                                                         "decision": asdict(decision), "context": p.get("context", {})})]


class ApprovalAgent(Agent):
    name, topics = "approval", ("approval.request",)

    def __init__(self, team):
        super().__init__(team)
        self.pending: dict[str, dict] = {}

    def handle(self, msg):
        aid = f"APR-{len(self.pending) + 1:05d}"
        self.pending[aid] = {**msg.payload, "approval_id": aid, "case_id": msg.case_id, "approved_by": [],
                             "status": "PENDING"}
        return [msg.reply("approval.notify", self.name, {"approval_id": aid, "approvers": msg.payload["approvers"],
                                                         "what": msg.payload["what"]})]

    def decide(self, approval_id: str, approver: str, approve: bool) -> dict:
        a = self.pending[approval_id]
        if a["status"] != "PENDING":
            return a
        if approver not in a["approvers"]:
            self.team.bus.publish(Message("security.alert", self.name, a["case_id"],
                                          {"reason": f"{approver} tried to approve {approval_id}"}))
            self.team.bus.run()
            raise GuardrailViolation(f"{approver} is not an approver for {approval_id}")
        msg = Message("approval.decision", self.name, a["case_id"], {"approval_id": approval_id,
                                                                     "approver": approver, "approve": approve})
        self.team.bus.publish(msg)
        if not approve:
            a["status"] = "DENIED"
            self.team.bus.publish(msg.reply("action.request", self.name, {"attempt": 1, "actions": [
                {"action": "update_case", "params": {"case_id": a["case_id"], "status": "Closed - Denied"}}]}))
        else:
            a["approved_by"] = list(dict.fromkeys(a["approved_by"] + [approver]))
            if set(a["approvers"]) <= set(a["approved_by"]):
                a["status"] = "APPROVED"
                self.team.bus.publish(msg.reply("action.request", self.name, {"attempt": 1,
                                                                              "actions": a["on_approve"]}))
        self.team.bus.run()
        return a


# ----------------------------------------------------------------------------------------------- specialists
class AccessAgent(Agent):
    name, topics = "access", ("route.access_request", "policy.decision")

    def handle(self, msg):
        p = msg.payload
        if msg.topic == "route.access_request":
            users = getattr(self.team.sf, "users", {}) or {}
            if self.team.sf.get_user(p["requester_email"]) is None:
                return self.to_human(msg, "requester not found in directory", "access_request")
            req = extract_access_request(p["text"], p["requester_email"], users)
            return [msg.reply("policy.evaluate", self.name, {"for": self.name, "request": asdict(req),
                                                             "requester_email": p["requester_email"]})]
        if p.get("for") != self.name:
            return None
        d, req, cid = p["decision"], p["request"], msg.case_id
        why = " ".join(d["reasons"])
        if d["outcome"] in ("NEEDS_INFO", "REJECT"):
            status = "Waiting on Requester" if d["outcome"] == "NEEDS_INFO" else "Closed - Not Eligible"
            return self.act(msg, [
                {"action": "post_comment", "params": {"case_id": cid, "body": f"Access request update: {why}"}},
                {"action": "update_case", "params": {"case_id": cid, "status": status}},
            ], {"status": "NEEDS_INFO" if d["outcome"] == "NEEDS_INFO" else "REJECTED_BY_POLICY",
                "category": "access_request", "summary": why})
        grant = [
            {"action": "assign_psg", "params": {"user": req["target_email"], "psg_api_name": req["psg_api_name"],
                                                "days": d["duration_days"]}},
            {"action": "post_comment", "params": {"case_id": cid, "body": f"{req['psg_api_name']} granted for "
                                                  f"{d['duration_days']} days, removed automatically on expiry."}},
            {"action": "update_case", "params": {"case_id": cid, "status": "Closed - Resolved"}},
        ]
        if d["outcome"] == "GRANT":
            return self.act(msg, grant, {"status": "AUTO_RESOLVED", "category": "access_request",
                                         "summary": f"granted {req['psg_api_name']} for {d['duration_days']} days"})
        return [
            msg.reply("approval.request", self.name, {"approvers": d["approvers"], "on_approve": grant,
                                                      "what": f"{req['psg_api_name']} for {req['target_email']}"}),
            msg.reply("action.request", self.name, {"attempt": 1, "actions": [
                {"action": "update_case", "params": {"case_id": cid, "status": "Pending Approval"}}]}),
            msg.reply("case.outcome", self.name, {"status": "PENDING_APPROVAL", "category": "access_request",
                                                  "summary": why}),
        ]


class IdentityAgent(Agent):
    """Logins and leavers. Asks the Knowledge agent for the right article before replying."""
    name, topics = "identity", ("route.login_issue", "route.offboarding", "kb.answer")

    def handle(self, msg):
        p, sf, cid = msg.payload, self.team.sf, msg.case_id
        if msg.topic == "route.login_issue":
            return [msg.reply("kb.query", self.name, {"for": self.name, "text": p["text"], "context": p})]
        if msg.topic == "kb.answer":
            if p.get("for") != self.name:
                return None
            ctx, kb = p["context"], p["answer"]
            cite = f" See {kb['article_id']}: {kb['title']}." if kb else ""
            user = sf.get_user(ctx["requester_email"])
            if user is None or not user.active or user.frozen or re.search(r"frozen", ctx["text"], re.I):
                return self.to_human(msg, "account frozen or inactive: security review first", "login_issue",
                                     "IT_Security", "ROUTED_WITH_DIAGNOSIS")
            if re.search(r"\bmfa\b|authenticator|verification|phone", ctx["text"], re.I):
                return self.to_human(msg, "MFA device change needs an engineer" + cite, "login_issue",
                                     status="ROUTED_WITH_DIAGNOSIS")
            return self.act(msg, [
                {"action": "reset_password", "params": {"user": user.email}},
                {"action": "post_comment", "params": {"case_id": cid, "body": "Reset link sent; it also unlocks the account." + cite}},
                {"action": "update_case", "params": {"case_id": cid, "status": "Closed - Resolved"}},
            ], {"status": "AUTO_RESOLVED", "category": "login_issue", "summary": "password reset sent",
                "kb_article": kb["article_id"] if kb else None})
        # offboarding
        email = extract_person(p["text"], p["requester_email"], getattr(sf, "users", {}) or {})
        leaver = sf.get_user(email) if email and email != p["requester_email"] else None
        if leaver is None:
            return self.to_human(msg, "could not identify the leaver", "offboarding")
        return [
            msg.reply("action.request", self.name, {"attempt": 1, "actions": [
                {"action": "freeze_user", "params": {"user": leaver.email}},
                {"action": "post_comment", "params": {"case_id": cid, "body": "User frozen. Reassign records and "
                                                      "queues before deactivation."}},
                {"action": "update_case", "params": {"case_id": cid, "status": "Pending Approval"}}]}),
            msg.reply("approval.request", self.name, {"approvers": [leaver.manager_email], "what": f"deactivate {leaver.email}",
                                                      "on_approve": [{"action": "update_case", "params": {
                                                          "case_id": cid, "status": "Closed - Resolved"}}]}),
            msg.reply("case.outcome", self.name, {"status": "PENDING_APPROVAL", "category": "offboarding",
                                                  "summary": f"{leaver.email} frozen; deactivation awaits manager"}),
        ]


class DiagnosisAgent(Agent):
    """Record-visibility cases: asks Policy which bundles the role should have, then prepares the checks."""
    name, topics = "diagnosis", ("route.record_visibility", "policy.answer")

    def handle(self, msg):
        p, sf = msg.payload, self.team.sf
        if msg.topic == "route.record_visibility":
            user = sf.get_user(p["requester_email"])
            if user is None:
                return self.to_human(msg, "requester not found", "record_visibility", "Access_Engineering")
            return [msg.reply("policy.eligible_bundles", self.name, {"for": self.name, "role": user.role,
                                                                      "context": p})]
        if p.get("for") != self.name:
            return None
        ctx = p["context"]
        user = sf.get_user(ctx["requester_email"])
        checks = [h for pat, h in VISIBILITY_HINTS if re.search(pat, ctx["text"], re.I)] or [VISIBILITY_HINTS[2][1]]
        missing = [b for b in p["eligible"] if b not in user.psgs]
        if missing:
            checks.append(f"User is missing role bundles {', '.join(missing)}; one may be the cause.")
        note = "Diagnosis prepared by agents:\n- " + "\n- ".join(checks)
        cid = msg.case_id
        return self.act(msg, [
            {"action": "post_comment", "params": {"case_id": cid, "body": note}},
            {"action": "update_case", "params": {"case_id": cid, "status": "New", "queue": "Access_Engineering"}},
        ], {"status": "ROUTED_WITH_DIAGNOSIS", "category": "record_visibility",
            "summary": f"{len(checks)} targeted checks for the access engineer"})


class IncidentAgent(Agent):
    name, topics = "incident", ("route.incident",)

    def __init__(self, team):
        super().__init__(team)
        self.open: list[tuple[str, str]] = []

    def handle(self, msg):
        p, cid = msg.payload, msg.case_id
        wide = re.search(r"whole team|everyone|multiple users|all users|affects the team|nightly|integration|sync|api|middleware|erp",
                         p["text"], re.I)
        priority = "High" if wide else "Medium"
        dup = None
        if self.open:
            vec = TfidfVectorizer().fit([t for _, t in self.open] + [p["text"]])
            sims = cosine_similarity(vec.transform([p["text"]]), vec.transform([t for _, t in self.open]))[0]
            dup = self.open[int(sims.argmax())][0] if sims.max() >= 0.55 else None
        self.open = (self.open + [(cid, p["text"])])[-50:]
        out = self.act(msg, [
            {"action": "post_comment", "params": {"case_id": cid, "body": f"Duplicate of {dup}." if dup else "New incident logged."}},
            {"action": "update_case", "params": {"case_id": cid, "status": "New", "queue": "Platform_Incidents",
                                                 "priority": priority}},
        ], {"status": "ROUTED_WITH_DIAGNOSIS", "category": "incident",
            "summary": f"priority {priority}" + (f", duplicate of {dup}" if dup else "")})
        out.append(msg.reply("problem.signal", self.name, {"text": p["text"], "duplicate_of": dup}))
        return out


class ServiceDeskAgent(Agent):
    """Represents the human service desk: parks the case in the right queue with the agents' notes."""
    name, topics = "service_desk", ("human.review",)

    def handle(self, msg):
        p, cid = msg.payload, msg.case_id
        if cid.startswith(("REVIEW", "MOVER", "TEAM")):
            return None
        return self.act(msg, [
            {"action": "post_comment", "params": {"case_id": cid, "body": f"Sent to a person: {p['reason']}"}},
            {"action": "update_case", "params": {"case_id": cid, "status": "New", "queue": p.get("queue", "IT_Service_Desk")}},
        ], {"status": p.get("status", "HUMAN_REVIEW"), "category": p.get("category", ""), "summary": p["reason"]})


# ----------------------------------------------------------------------------------------------- execution / monitoring
class ExecutorAgent(Agent):
    """The only agent allowed to change Salesforce. Enforces allow-list, idempotency and step limits."""
    name, topics = "executor", ("action.request",)

    def __init__(self, team):
        super().__init__(team)
        self.exec = ActionExecutor(team.sf, team.audit, team.dry_run)
        self.steps: dict[str, list[str]] = defaultdict(list)

    def handle(self, msg):
        actions, sf = list(msg.payload["actions"]), self.team.sf
        for i, a in enumerate(actions):
            params = dict(a["params"])
            if "user" in params and isinstance(params["user"], str):
                params["user"] = sf.get_user(params["user"])
            try:
                result = self.exec.run(msg.case_id, a["action"], self.steps[msg.case_id], **params)
            except GuardrailViolation as e:
                return [msg.reply("human.review", self.name, {"reason": f"guardrail: {e}"})]
            except Exception as e:  # Salesforce error: hand to the Monitor agent with what is left to do
                return [msg.reply("action.failed", self.name, {"error": str(e), "failed": a, "remaining": actions[i:],
                                                               "attempt": msg.payload.get("attempt", 1)})]
            if a["action"] in ("assign_psg", "revoke_psg"):
                self.team.bus.publish(msg.reply("action.verify", self.name, {**a["params"], "action": a["action"]}))
        return [msg.reply("action.done", self.name, {"count": len(actions)})]


class MonitorAgent(Agent):
    """Retries temporary failures with backoff, dead-letters the rest, and reconciles access changes."""
    name, topics = "monitor", ("action.failed", "action.verify")
    MAX_ATTEMPTS = 3

    def __init__(self, team):
        super().__init__(team)
        self.dead_letters: list[dict] = []
        self.retries = 0
        self.reconciled = Counter()

    def handle(self, msg):
        p = msg.payload
        if msg.topic == "action.verify":
            user = self.team.sf.get_user(p["user"])
            present = user is not None and p["psg_api_name"] in user.psgs
            ok = present if p["action"] == "assign_psg" else not present
            self.reconciled["ok" if ok else "mismatch"] += 1
            if ok:
                return [msg.reply("action.verified", self.name, {"summary": f"{p['action']} {p['psg_api_name']} "
                                                                            f"confirmed in Salesforce"})]
            return [msg.reply("human.review", self.name, {"reason": f"reconciliation mismatch: {p['action']} "
                                                                    f"{p['psg_api_name']} for {p['user']}"})]
        retriable = any(code in p["error"] for code in RETRIABLE)
        if retriable and p["attempt"] < self.MAX_ATTEMPTS:
            self.retries += 1
            backoff = 2 ** p["attempt"]   # seconds; logged, not slept, in the demo
            return [msg.reply("action.request", self.name, {"actions": p["remaining"], "attempt": p["attempt"] + 1,
                                                            "backoff_s": backoff})]
        self.dead_letters.append({"case_id": msg.case_id, **p})
        return [msg.reply("human.review", self.name, {"reason": f"dead letter after {p['attempt']} attempts: {p['error']}"})]


# ----------------------------------------------------------------------------------------------- governance / problem / audit
class _BusExecutor:
    """Lets the Governance logic send its changes through the Executor agent instead of touching Salesforce."""

    def __init__(self, team):
        self.team = team
        self.n = 0

    def run(self, cid, action, steps, **kwargs):
        params = {k: (v.email if hasattr(v, "email") else v) for k, v in kwargs.items()}
        self.n += 1   # each change gets its own reference, so the per-case step limit applies per change
        self.team.bus.publish(Message("action.request", "governance", f"{cid}#{self.n:05d}", {"attempt": 1,
                                                                             "actions": [{"action": action, "params": params}]}))
        return "queued"


class GovernanceAgent(Agent):
    name, topics = "governance", ("governance.scan", "governance.role_change")

    def __init__(self, team):
        super().__init__(team)
        self.gov = Governance(team.sf, team.policy, team.audit, _BusExecutor(team))
        self.campaigns = {}

    def handle(self, msg):
        if msg.topic == "governance.scan":
            camp = self.gov.scan(msg.case_id)
            self.campaigns[msg.case_id] = camp
            return [msg.reply("governance.review_ready", self.name, {**self.gov.summary(camp),
                                                                     "managers": len(camp.by_manager())})]
        r = self.gov.role_change(msg.payload["user_email"], msg.payload["new_role"], msg.payload.get("source", "HR"))
        return [msg.reply("governance.role_changed", self.name, r)]


class ProblemAgent(Agent):
    """Problem management: finds the issues that keep coming back and which ones to automate next."""
    name, topics = "problem", ("problem.signal", "case.outcome", "case.classified")

    def __init__(self, team):
        super().__init__(team)
        self.cases: dict[str, tuple[str, str]] = {}
        self.outcomes: dict[str, str] = {}
        self.duplicates = 0

    def observe(self, case_id: str, category: str, text: str) -> None:
        self.cases[case_id] = (category, text)

    def handle(self, msg):
        if msg.topic == "case.classified":
            self.observe(msg.case_id, msg.payload["category"], msg.payload["text"])
        elif msg.topic == "case.outcome":
            self.outcomes[msg.case_id] = msg.payload["status"]
        elif msg.payload.get("duplicate_of"):
            self.duplicates += 1
        return None

    def report(self, k: int = 8) -> list[dict]:
        ids = list(self.cases)
        if len(ids) < k:
            return []
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        from ..data import FIRST, LAST
        names = {w.lower() for w in FIRST + LAST}
        def clean(t: str) -> str:   # remove emails, names and numbers so themes describe the problem
            t = re.sub(r"\S+@\S+", " ", t.lower())
            return " ".join(w for w in re.findall(r"[a-z]+", t) if w not in names)
        texts = [clean(self.cases[i][1]) for i in ids]
        stop = list(ENGLISH_STOP_WORDS | {"hi", "team", "please", "need", "needs", "like", "just", "com", "example",
                                          "help", "quick", "question", "salesforce", "getting", "really", "way"})
        vec = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=2)
        X = vec.fit_transform(texts)
        labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
        terms = vec.get_feature_names_out()
        out = []
        for c in range(k):
            members = [ids[j] for j in range(len(ids)) if labels[j] == c]
            centroid = X[[j for j in range(len(ids)) if labels[j] == c]].mean(axis=0).A1
            top = [terms[t] for t in centroid.argsort()[::-1][:4]]
            human = sum(1 for m in members if self.outcomes.get(m) in ("HUMAN_REVIEW", "ROUTED_WITH_DIAGNOSIS"))
            out.append({"theme": ", ".join(top), "cases": len(members),
                        "category": Counter(self.cases[m][0] for m in members).most_common(1)[0][0],
                        "still_handled_by_people_pct": round(100 * human / len(members), 1)})
        out.sort(key=lambda r: -(r["cases"] * r["still_handled_by_people_pct"]))
        for r in out:
            heavy = r["still_handled_by_people_pct"] >= 40 and r["cases"] >= 10
            if heavy and r["category"] == "how_to":
                r["recommendation"] = "Knowledge gap: write or improve an article for this question"
            elif heavy and r["category"] in ("login_issue", "access_request", "offboarding"):
                r["recommendation"] = "Automation candidate: repeatable identity/access workflow still done by hand"
            elif heavy:
                r["recommendation"] = "Engineer-assist candidate: richer diagnosis or a runbook would cut handling time"
            elif r["still_handled_by_people_pct"] < 20:
                r["recommendation"] = "Mostly automated: monitor quality"
            else:
                r["recommendation"] = "Review next quarter"
        return out


class AuditAgent(Agent):
    name = "audit"

    def __init__(self, team):
        self.team = team
        team.bus.subscribe("*", self.handle)

    def handle(self, msg):
        detail = {k: v for k, v in msg.payload.items() if k not in ("context", "text", "description")}
        self.team.audit.write(msg.case_id, msg.sender, msg.topic, {"msg": msg.msg_id, "reply_to": msg.reply_to,
                                                                    "hops": msg.hops, **_safe(detail)})


def _safe(d: dict) -> dict:
    return {k: (v if isinstance(v, (str, int, float, bool, type(None), list, dict)) else str(v)) for k, v in d.items()}


# ----------------------------------------------------------------------------------------------- the team
class AgentTeam:
    def __init__(self, model: CaseTriageModel, retriever: HybridRetriever, policy: AccessPolicy, sf,
                 audit: AuditLog, dry_run: bool = False, llm: LLMReasoner | None = None):
        self.model, self.retriever, self.policy, self.sf, self.audit = model, retriever, policy, sf, audit
        self.dry_run, self.llm = dry_run, llm or LLMReasoner()
        self.bus = MessageBus()
        self.outcomes: dict[str, dict] = {}
        self.bus.subscribe("case.outcome", lambda m: self.outcomes.__setitem__(m.case_id, m.payload))
        self.audit_agent = AuditAgent(self)
        self.problem = ProblemAgent(self)
        self.agents = [IntakeAgent(self), TriageAgent(self), KnowledgeAgent(self), PolicyAgent(self),
                       AccessAgent(self), IdentityAgent(self), DiagnosisAgent(self), IncidentAgent(self),
                       ServiceDeskAgent(self), ExecutorAgent(self), MonitorAgent(self), GovernanceAgent(self)]
        self.approval = ApprovalAgent(self)
        self.agents += [self.approval, self.problem, self.audit_agent]
        self.monitor = next(a for a in self.agents if isinstance(a, MonitorAgent))
        self.governance = next(a for a in self.agents if isinstance(a, GovernanceAgent))

    def submit(self, case_id: str, subject: str, description: str, requester_email: str) -> dict:
        self.bus.publish(Message("case.new", "salesforce", case_id, {"case_id": case_id, "subject": subject,
                                                                     "description": description,
                                                                     "requester_email": requester_email}))
        self.bus.run()
        return self.outcomes.get(case_id, {})

    def transcript(self, case_id: str) -> list[str]:
        lines = []
        for m in self.bus.conversation(case_id):
            info = {k: v for k, v in m.payload.items() if k in ("category", "confidence", "reason", "status", "summary",
                                                                 "approvers", "error", "attempt", "backoff_s", "for")}
            if m.topic == "action.request":
                info["actions"] = [a["action"] for a in m.payload["actions"]]
            if m.topic == "policy.decision":
                info["decision"] = m.payload["decision"]["outcome"]
            if m.topic == "kb.answer":
                info["article"] = (m.payload["answer"] or {}).get("article_id")
            lines.append(f"[{m.msg_id:>5}] {m.sender:>12} → {m.topic:<26} {info}")
        return lines

    @property
    def agent_names(self) -> list[str]:
        return [a.name for a in self.agents]


class FlakySalesforce:
    """Wraps the mock org and injects realistic failures (record locks, API limits) to exercise the Monitor."""

    def __init__(self, inner, failure_rate: float = 0.08, seed: int = 3):
        self.inner, self.rate, self.rnd = inner, failure_rate, random.Random(seed)
        self.injected = Counter()

    def __getattr__(self, item):
        attr = getattr(self.inner, item)
        if item in ("assign_psg", "revoke_psg", "freeze_user", "reset_password") and callable(attr):
            def wrapped(*a, **k):
                r = self.rnd.random()
                if r < self.rate * 0.85:
                    self.injected["UNABLE_TO_LOCK_ROW"] += 1
                    raise RuntimeError("UNABLE_TO_LOCK_ROW: unable to obtain exclusive access to this record")
                if r < self.rate:
                    self.injected["INVALID_CROSS_REFERENCE_KEY"] += 1
                    raise RuntimeError("INVALID_CROSS_REFERENCE_KEY: invalid permission set group id")
                return attr(*a, **k)
            return wrapped
        return attr
