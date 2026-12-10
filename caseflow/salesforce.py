"""Salesforce adapter.

The orchestrator only talks to this interface. `MockSalesforce` runs the demo offline;
`LiveSalesforce` performs the same operations against a real org through the REST API
(simple-salesforce), using an integration user with least-privilege permissions.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Protocol

from .data import User


class SalesforceAdapter(Protocol):
    def get_user(self, email: str) -> User | None: ...
    def assign_psg(self, user: User, psg_api_name: str, days: int) -> str: ...
    def revoke_psg(self, user: User, psg_api_name: str) -> str: ...
    def all_users(self) -> list[User]: ...
    def reset_password(self, user: User) -> str: ...
    def freeze_user(self, user: User) -> str: ...
    def post_comment(self, case_id: str, body: str) -> str: ...
    def update_case(self, case_id: str, status: str, queue: str | None = None, priority: str | None = None) -> str: ...


def _expiry(days: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S.000+0000")


class MockSalesforce:
    """In-memory org used for the offline demo and tests."""

    def __init__(self, directory: dict[str, User]):
        self.users = directory
        self.assignments: list[dict] = []
        self.revocations: list[dict] = []
        self.comments: list[dict] = []
        self.cases: dict[str, dict] = {}
        self.events: list[str] = []

    def get_user(self, email: str) -> User | None:
        return self.users.get((email or "").lower())

    def assign_psg(self, user: User, psg_api_name: str, days: int) -> str:
        user.psgs.append(psg_api_name)
        rec = {"AssigneeId": user.id, "PermissionSetGroup": psg_api_name, "ExpirationDate": _expiry(days)}
        self.assignments.append(rec)
        return f"PSA-{len(self.assignments):05d}"

    def revoke_psg(self, user: User, psg_api_name: str) -> str:
        if psg_api_name in user.psgs:
            user.psgs.remove(psg_api_name)
        self.revocations.append({"AssigneeId": user.id, "PermissionSetGroup": psg_api_name})
        return "revoked"

    def all_users(self) -> list[User]:
        return [u for u in self.users.values() if u.active]

    def reset_password(self, user: User) -> str:
        self.events.append(f"reset:{user.email}")
        return "reset-email-sent"

    def freeze_user(self, user: User) -> str:
        user.frozen = True
        self.events.append(f"freeze:{user.email}")
        return "frozen"

    def post_comment(self, case_id: str, body: str) -> str:
        self.comments.append({"ParentId": case_id, "CommentBody": body})
        return f"CC-{len(self.comments):05d}"

    def update_case(self, case_id: str, status: str, queue: str | None = None, priority: str | None = None) -> str:
        self.cases[case_id] = {"Status": status, "Queue": queue, "Priority": priority}
        return case_id


class LiveSalesforce:
    """Real org adapter. Credentials come from environment variables, never from code."""

    def __init__(self):
        from simple_salesforce import Salesforce  # imported lazily so the demo runs without it

        self.sf = Salesforce(
            username=os.environ["SF_USERNAME"],
            password=os.environ["SF_PASSWORD"],
            security_token=os.environ.get("SF_TOKEN", ""),
            domain=os.environ.get("SF_DOMAIN", "login"),
        )
        self._queue_ids: dict[str, str] = {}

    @staticmethod
    def _q(value: str) -> str:
        return value.replace("\\", "\\\\").replace("'", "\\'")  # SOQL injection guard

    def get_user(self, email: str) -> User | None:
        r = self.sf.query(
            "SELECT Id, Name, Email, IsActive, UserRole.Name, Manager.Email FROM User "
            f"WHERE Email = '{self._q(email)}' LIMIT 1")
        if not r["records"]:
            return None
        u = r["records"][0]
        login = self.sf.query(f"SELECT IsFrozen FROM UserLogin WHERE UserId = '{u['Id']}' LIMIT 1")["records"]
        psas = self.sf.query(
            "SELECT PermissionSetGroup.DeveloperName FROM PermissionSetAssignment "
            f"WHERE AssigneeId = '{u['Id']}' AND PermissionSetGroupId != null")["records"]
        return User(id=u["Id"], name=u["Name"], email=u["Email"], role=(u.get("UserRole") or {}).get("Name", ""),
                    manager_email=(u.get("Manager") or {}).get("Email", ""), active=u["IsActive"],
                    frozen=bool(login and login[0]["IsFrozen"]),
                    psgs=[p["PermissionSetGroup"]["DeveloperName"] for p in psas])

    def assign_psg(self, user: User, psg_api_name: str, days: int) -> str:
        psg = self.sf.query(
            f"SELECT Id FROM PermissionSetGroup WHERE DeveloperName = '{self._q(psg_api_name)}' LIMIT 1")["records"][0]
        # Assigning a group: set PermissionSetGroupId; ExpirationDate makes Salesforce remove it automatically.
        res = self.sf.PermissionSetAssignment.create({
            "AssigneeId": user.id, "PermissionSetGroupId": psg["Id"], "ExpirationDate": _expiry(days)})
        return res["id"]

    def revoke_psg(self, user: User, psg_api_name: str) -> str:
        rows = self.sf.query(
            "SELECT Id FROM PermissionSetAssignment WHERE AssigneeId = '" + user.id + "' "
            f"AND PermissionSetGroup.DeveloperName = '{self._q(psg_api_name)}'")["records"]
        for r in rows:
            self.sf.PermissionSetAssignment.delete(r["Id"])
        return f"revoked:{len(rows)}"

    def all_users(self) -> list[User]:
        # Two bulk queries (users, then all group assignments) instead of one query per user.
        groups: dict[str, list[str]] = {}
        for p in self.sf.query_all(
                "SELECT AssigneeId, PermissionSetGroup.DeveloperName FROM PermissionSetAssignment "
                "WHERE PermissionSetGroupId != null AND Assignee.IsActive = true")["records"]:
            groups.setdefault(p["AssigneeId"], []).append(p["PermissionSetGroup"]["DeveloperName"])
        users = []
        for u in self.sf.query_all(
                "SELECT Id, Name, Email, LastLoginDate, UserRole.Name, Manager.Email FROM User "
                "WHERE IsActive = true AND UserType = 'Standard'")["records"]:
            last = u.get("LastLoginDate")
            days = None if not last else (datetime.now(timezone.utc) - datetime.fromisoformat(
                last.replace("+0000", "+00:00"))).days
            users.append(User(id=u["Id"], name=u["Name"], email=u["Email"], role=(u.get("UserRole") or {}).get("Name", ""),
                              manager_email=(u.get("Manager") or {}).get("Email", ""), active=True,
                              psgs=groups.get(u["Id"], []), last_login_days=days))
        return users

    def reset_password(self, user: User) -> str:
        self.sf.restful(f"sobjects/User/{user.id}/password", method="DELETE")  # emails a reset link
        return "reset-email-sent"

    def freeze_user(self, user: User) -> str:
        login = self.sf.query(f"SELECT Id FROM UserLogin WHERE UserId = '{user.id}' LIMIT 1")["records"][0]
        self.sf.UserLogin.update(login["Id"], {"IsFrozen": True})
        return "frozen"

    def post_comment(self, case_id: str, body: str) -> str:
        return self.sf.CaseComment.create({"ParentId": case_id, "CommentBody": body, "IsPublished": True})["id"]

    def update_case(self, case_id: str, status: str, queue: str | None = None, priority: str | None = None) -> str:
        fields: dict = {"Status": status}
        if priority:
            fields["Priority"] = priority
        if queue:
            if queue not in self._queue_ids:
                q = self.sf.query(
                    f"SELECT Id FROM Group WHERE Type = 'Queue' AND DeveloperName = '{self._q(queue)}' LIMIT 1")
                self._queue_ids[queue] = q["records"][0]["Id"]
            fields["OwnerId"] = self._queue_ids[queue]
        self.sf.Case.update(case_id, fields)
        return case_id
