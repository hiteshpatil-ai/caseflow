"""Optional LLM reasoning for the agent team.

If ANTHROPIC_API_KEY or OPENAI_API_KEY is set, the Triage agent asks the LLM for a second opinion on
cases the ML model is unsure about. The LLM can only choose from the fixed category list, its answer is
validated, and the policy engine and approvals still sit in front of every action. Without a key the
team runs fully offline and unsure cases go to a person.
"""
from __future__ import annotations

import json
import os
import urllib.request

CATEGORIES = ["access_request", "login_issue", "record_visibility", "how_to", "incident", "offboarding", "unknown"]
PROMPT = ("You triage internal Salesforce IT support cases. Reply with JSON only: "
          '{"category": one of ' + json.dumps(CATEGORIES) + ', "confidence": 0-1, "reason": short}. '
          "Use 'unknown' if unsure. Case:\n")


class LLMReasoner:
    def __init__(self):
        self.provider = ("anthropic" if os.environ.get("ANTHROPIC_API_KEY")
                         else "openai" if os.environ.get("OPENAI_API_KEY") else None)

    @property
    def available(self) -> bool:
        return self.provider is not None

    def classify(self, text: str) -> dict | None:
        if not self.available:
            return None
        try:
            raw = self._call(PROMPT + text[:4000])
            out = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
            if out.get("category") not in CATEGORIES:
                return None
            out["confidence"] = max(0.0, min(1.0, float(out.get("confidence", 0))))
            return out
        except Exception:  # network, quota or parsing problems: fail safe to a human
            return None

    def _call(self, prompt: str) -> str:
        if self.provider == "anthropic":
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=json.dumps({"model": os.environ.get("CASEFLOW_LLM_MODEL", "claude-sonnet-4-5"),
                                 "max_tokens": 200, "messages": [{"role": "user", "content": prompt}]}).encode(),
                headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
                         "content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read())["content"][0]["text"]
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps({"model": os.environ.get("CASEFLOW_LLM_MODEL", "gpt-4o-mini"),
                             "messages": [{"role": "user", "content": prompt}],
                             "response_format": {"type": "json_object"}}).encode(),
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
