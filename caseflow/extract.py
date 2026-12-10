"""Deterministic entity extraction for access and offboarding cases.

Pulls out who the request is for, which permission set group, how long, and whether a manager
approval is stated. Deterministic on purpose: these fields drive real access changes, so they
must be predictable and testable.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .data import PSG_CATALOG, User

_EMAIL = re.compile(r"[a-z0-9._%+'-]+@[a-z0-9.-]+\.[a-z]{2,}", re.I)
_DAYS = re.compile(r"(\d+)\s*(day|days|week|weeks|month|months)", re.I)
_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4}
_APPROVAL = re.compile(r"(approved by my manager|manager has approved|manager approved)", re.I)


@dataclass
class AccessRequest:
    target_email: str | None
    psg_api_name: str | None
    psg_match_score: float
    duration_days: int | None
    manager_approval_stated: bool
    justification: str


def _duration(text: str) -> int | None:
    t = text.lower()
    if "end of the quarter" in t:
        return 60
    m = _DAYS.search(t)
    if not m:
        for w, n in _WORDNUM.items():
            m2 = re.search(rf"\b{w}\s+(day|week|month)s?\b", t)
            if m2:
                return n * {"day": 1, "week": 7, "month": 30}[m2.group(1)]
        return None
    n, unit = int(m.group(1)), m.group(2).lower()
    return n * (1 if unit.startswith("day") else 7 if unit.startswith("week") else 30)


def _psg(text: str) -> tuple[str | None, float]:
    t = text.lower()
    best, best_score = None, 0.0
    for api, label in PSG_CATALOG.items():
        lab = label.lower()
        if lab in t:
            return api, 1.0
        # fuzzy fallback for typos, e.g. "finanse reporting"
        for i in range(max(1, len(t) - len(lab) + 1)):
            window = t[i:i + len(lab)]
            s = difflib.SequenceMatcher(None, lab, window).ratio()
            if s > best_score:
                best, best_score = api, s
    return (best, best_score) if best_score >= 0.85 else (None, best_score)


def _person(text: str, requester: str, directory: dict[str, User]) -> str | None:
    # Check every address: subjects are often truncated, so the first match can be a cut-off email.
    for m in _EMAIL.finditer(text):
        if m.group(0).lower() in directory:
            return m.group(0).lower()
    low = text.lower()
    for u in directory.values():
        if u.name.lower() in low:
            return u.email
    if re.search(r"\b(my user|for me|i'd like|can i get|my access)\b", low):
        return requester
    return None


def extract_access_request(text: str, requester: str, directory: dict[str, User]) -> AccessRequest:
    psg, score = _psg(text)
    return AccessRequest(
        target_email=_person(text, requester, directory),
        psg_api_name=psg,
        psg_match_score=round(score, 2),
        duration_days=_duration(text),
        manager_approval_stated=bool(_APPROVAL.search(text)),
        justification=text[:240],
    )


def extract_person(text: str, requester: str, directory: dict[str, User]) -> str | None:
    return _person(text, requester, directory)
