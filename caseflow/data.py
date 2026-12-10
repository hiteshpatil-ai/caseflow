"""Synthetic data for the demo: an IT/access case stream, a user directory and a knowledge base.

Train and test cases are generated from DIFFERENT phrasing pools, so the evaluation measures
generalisation to new wording rather than memorised templates.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

CATEGORIES = [
    "access_request",
    "login_issue",
    "record_visibility",
    "how_to",
    "incident",
    "offboarding",
]

PSG_CATALOG = {
    "Sales_Core": "Sales Core",
    "Reports_Viewer": "Reports Viewer",
    "Sales_Ops_Admin": "Sales Ops Admin",
    "Data_Export": "Data Export",
    "Service_Core": "Service Core",
    "Knowledge_Author": "Knowledge Author",
    "Finance_Reporting": "Finance Reporting",
    "Marketing_Core": "Marketing Core",
}

ROLES = ["Sales Rep", "Sales Ops", "Support Agent", "Finance Analyst", "Marketing Specialist"]

FIRST = ["Aoife", "Ciaran", "Niamh", "Sean", "Priya", "Tomasz", "Lucia", "Oisin", "Maria", "Arjun",
         "Grace", "Liam", "Fatima", "Conor", "Mei", "Eoin", "Sofia", "Darragh", "Ana", "Rohan"]
LAST = ["Byrne", "Murphy", "Kelly", "Walsh", "Sharma", "Nowak", "Garcia", "Doyle", "Silva", "Patel",
        "Ryan", "O'Brien", "Khan", "Lynch", "Chen", "Nolan", "Rossi", "Kavanagh", "Costa", "Iyer"]


@dataclass
class User:
    id: str
    name: str
    email: str
    role: str
    manager_email: str
    active: bool = True
    frozen: bool = False
    psgs: list[str] = field(default_factory=list)
    last_login_days: int | None = 1      # days since last login; None = never logged in


def build_org(n: int = 500, seed: int = 21, policy_path=None) -> dict[str, User]:
    """A larger synthetic org with realistic access drift, for access reviews and movers.

    Most users hold their role's bundles; some carry leftovers from old roles, some hold high-risk
    access, and some have not logged in for months.
    """
    import json
    from pathlib import Path
    cfg = json.loads(Path(policy_path or Path(__file__).resolve().parent.parent / "config" / "access_policy.json").read_text())
    elig, high = cfg["role_eligibility"], [k for k, v in cfg["permission_set_groups"].items() if v["risk"] == "high"]
    rnd = random.Random(seed)
    users: dict[str, User] = {}
    managers: list[str] = []
    for i in range(n):
        f, l = rnd.choice(FIRST), rnd.choice(LAST)
        email = f"{f.lower()}.{l.lower().replace(chr(39), '')}{i}@example.com"
        role = rnd.choice(ROLES)
        u = User(id=f"005{i:015d}"[:18], name=f"{f} {l}", email=email, role=role, manager_email="")
        baseline = cfg["role_baseline"][role]
        u.psgs = [baseline] + [p for p in elig[role] if p != baseline and p not in high and rnd.random() < 0.5]
        if rnd.random() < 0.12:                                  # drift: leftover access from a previous role
            other = rnd.choice([r for r in ROLES if r != role])
            u.psgs.append(rnd.choice([p for p in elig[other] if p not in elig[role]] or elig[other]))
        if rnd.random() < 0.08:                                  # holds high-risk access
            u.psgs.append(rnd.choice(high))
        r = rnd.random()
        u.last_login_days = None if r < 0.03 else rnd.randint(91, 400) if r < 0.12 else rnd.randint(0, 30)
        u.psgs = list(dict.fromkeys(u.psgs))
        users[email] = u
        if i < 25:
            managers.append(email)
    for u in users.values():
        u.manager_email = rnd.choice([m for m in managers if m != u.email])
    return users


def build_directory(seed: int = 7) -> dict[str, User]:
    rnd = random.Random(seed)
    users: dict[str, User] = {}
    managers = []
    for i, (f, l) in enumerate(zip(FIRST, LAST)):
        email = f"{f.lower()}.{l.lower().replace(chr(39), '')}@example.com"
        role = ROLES[i % len(ROLES)]
        users[email] = User(id=f"005{i:015d}"[:18], name=f"{f} {l}", email=email, role=role, manager_email="")
        if i < 5:
            managers.append(email)
    for u in users.values():
        u.manager_email = rnd.choice([m for m in managers if m != u.email])
    return users


# ---------------------------------------------------------------------------------------------
# Phrasing pools. Index 0 = training phrasings, index 1 = held-out test phrasings.
# ---------------------------------------------------------------------------------------------
POOLS: dict[str, tuple[list[str], list[str]]] = {
    "access_request": (
        [
            "Please grant {user} access to {psg} {dur}. {reason}. {appr}",
            "Can I get the {psg} permission set group {dur}? {reason}. {appr}",
            "Requesting {psg} access for {user}, needed {dur}. {appr}",
            "Need {psg} added to my user {dur} to {reason_l}. {appr}",
            "{user} needs {psg} permissions {dur}. {reason}. {appr}",
            "Access request: {psg} for {user}, duration {dur}. {appr}",
        ],
        [
            "Hi team, could you provision {psg} for {user}? It's only needed {dur}. {reason}. {appr}",
            "I'd like temporary {psg} rights {dur} please, {reason_l}. {appr}",
            "New starter {user} requires {psg} {dur}. {appr}",
            "Could {psg} be assigned to {user} {dur}? {appr}",
        ],
    ),
    "login_issue": (
        [
            "I'm locked out of Salesforce after too many attempts, please help",
            "Can't log in, my password expired and the reset email never arrived",
            "Login failing with invalid username or password since this morning",
            "MFA prompt keeps failing on my new phone, can't sign in",
            "Please reset my Salesforce password, I forgot it",
            "My account says it is frozen when I try to log in",
        ],
        [
            "Getting 'too many login attempts' error, account seems locked",
            "Unable to sign in to the org, authenticator app was reset",
            "Password reset link expired, still cannot access Salesforce",
            "Locked out again after changing laptops, need a reset",
        ],
    ),
    "record_visibility": (
        [
            "I can't see the {obj} that {other} owns even though we're on the same team",
            "Getting insufficient privileges when opening an {obj} record",
            "The {obj} list view shows fewer records than my colleague sees",
            "I can open the {obj} but the {fld} field is missing for me",
            "Record not visible: {obj} shared with my team doesn't show up",
            "Why can't I edit this {obj}? It says read only",
        ],
        [
            "{other} shared an {obj} with me but I still get an access error",
            "Some {obj} records disappeared from my report, others can still see them",
            "Can't find the {fld} field on {obj}, my manager can see it",
            "Opening the {obj} gives a privileges error for me only",
        ],
    ),
    "how_to": (
        [
            "How do I export a report to Excel?",
            "How can I create a new list view for my {obj} records?",
            "Where do I find the dashboard for my team's pipeline?",
            "How do I add a field to my report columns?",
            "What's the process to subscribe to a report by email?",
            "How do I change my default app in Salesforce?",
        ],
        [
            "Is there a way to schedule a report so it lands in my inbox weekly?",
            "Quick question, how do I filter a list view by owner?",
            "Where can I change which app opens when I log in?",
            "How do I download report results as a CSV?",
        ],
    ),
    "incident": (
        [
            "Salesforce is throwing an error when saving {obj} records for the whole team",
            "The lead assignment flow failed overnight, new leads have no owner",
            "Integration with the billing system stopped syncing {obj} data",
            "Page is very slow and timing out for everyone in the office",
            "Unhandled fault error emails from a flow since the last release",
            "Our nightly data import job failed with an API limit error",
        ],
        [
            "Multiple users report a flow error when creating {obj} records",
            "Sync between Salesforce and the ERP has been broken since 9am",
            "We keep getting an unexpected exception on save, affects the team",
            "API calls from the middleware are failing with limit exceeded",
        ],
    ),
    "offboarding": (
        [
            "{user} is leaving the company on Friday, please remove their access",
            "Offboarding request: {user} last day is today",
            "Please deactivate {user}, they have left the business",
            "{user} has resigned, revoke Salesforce access and reassign records",
            "Leaver notification for {user}, effective end of week",
            "Remove all permissions for {user}, contract ended",
        ],
        [
            "HR confirmed {user} finishes up tomorrow, can you shut down their login?",
            "{user} won't be with us after this week, please handle their Salesforce account",
            "Please process the exit for {user}, final day was yesterday",
            "Contractor {user} engagement has ended, disable their account",
        ],
    ),
}

DURATIONS = [("for 7 days", 7), ("for 2 weeks", 14), ("for 30 days", 30), ("for one month", 30),
             ("for 3 days", 3), ("until the end of the quarter", 60), ("for 90 days", 90)]
REASONS = ["Covering for a colleague on leave", "Needed for the quarter-end close",
           "Working on a data clean-up project", "Supporting a customer migration"]
APPROVALS = ["Approved by my manager.", "My manager has approved this.", "", ""]
OBJECTS = ["Opportunity", "Account", "Case", "Contact", "Lead"]
FIELDS = ["Discount", "Annual Revenue", "Margin", "Phone"]


@dataclass
class SyntheticCase:
    case_id: str
    subject: str
    description: str
    requester_email: str
    label: str


def generate_cases(n: int, split: int, seed: int, directory: dict[str, User],
                   eligibility: dict[str, list[str]] | None = None) -> list[SyntheticCase]:
    """split=0 -> training phrasings, split=1 -> held-out phrasings."""
    rnd = random.Random(seed)
    emails = list(directory)
    weights = {"access_request": 0.30, "login_issue": 0.18, "record_visibility": 0.14,
               "how_to": 0.16, "incident": 0.12, "offboarding": 0.10}
    cats = list(weights)
    out: list[SyntheticCase] = []
    for i in range(n):
        cat = rnd.choices(cats, weights=[weights[c] for c in cats])[0]
        tmpl = rnd.choice(POOLS[cat][split])
        requester = rnd.choice(emails)
        target = rnd.choice(emails)
        dur_text, _ = rnd.choice(DURATIONS)
        reason = rnd.choice(REASONS)
        psg = rnd.choice(list(PSG_CATALOG.values()))
        if eligibility and rnd.random() < 0.8:  # most real requests ask for access the role is eligible for
            psg = PSG_CATALOG[rnd.choice(eligibility[directory[target].role])]
        text = tmpl.format(
            user=directory[target].email if rnd.random() < 0.7 else directory[target].name,
            psg=psg, dur=dur_text, reason=reason, reason_l=reason.lower(),
            appr=rnd.choice(APPROVALS), obj=rnd.choice(OBJECTS),
            other=directory[rnd.choice(emails)].name, fld=rnd.choice(FIELDS),
        )
        subject = re.split(r"[.?!](?:\s|$)", text)[0][:70]
        out.append(SyntheticCase(f"500{split}{seed % 10}{i:012d}"[:18], subject, text, requester, cat))
    return out


KNOWLEDGE_BASE = [
    ("KB-001", "Export a report to Excel or CSV",
     "Open the report, click the arrow next to Edit and choose Export. Select Formatted Report for Excel (.xlsx) "
     "or Details Only for CSV. Large exports may be limited by your Export Reports permission."),
    ("KB-002", "Create or filter a list view",
     "Go to the object tab, open the list view controls (gear icon) and choose New. Add filters such as Owner, "
     "Stage or Created Date, and choose who can see the list view."),
    ("KB-003", "Subscribe to or schedule a report by email",
     "Open the report and click Subscribe. Choose the frequency (daily, weekly, monthly), time and recipients. "
     "Subscriptions run as the subscribing user."),
    ("KB-004", "Add or remove report columns and fields",
     "Edit the report, open the Outline panel and drag fields into Columns. If a field is missing, field-level "
     "security may be hiding it from you."),
    ("KB-005", "Change your default app",
     "Open the App Launcher and pin your preferred app, or ask your admin to set the default app on your profile."),
    ("KB-006", "Find your team pipeline dashboard",
     "Open the Dashboards tab and search for 'Team Pipeline'. If it is missing, you may not have access to the "
     "dashboard folder."),
    ("KB-010", "Locked out after too many login attempts",
     "Accounts lock after repeated failed logins. An admin can unlock the user, or a password reset will unlock it. "
     "Check Login History for the failure reason before resetting."),
    ("KB-011", "Reset an expired or forgotten password",
     "Use Forgot Password on the login page. If the reset email does not arrive or the link expired, IT can trigger "
     "a reset that sends a new link to the email on your user record."),
    ("KB-012", "MFA or authenticator problems",
     "If you changed phone or reset your authenticator app, IT must disconnect the old verification method so you "
     "can register the new device at next login."),
    ("KB-013", "Frozen user accounts",
     "A frozen account cannot log in. Freezing is used for security events and offboarding. Contact IT to check "
     "why the account was frozen before it is unfrozen."),
]
