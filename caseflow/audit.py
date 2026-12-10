"""Tamper-evident audit log.

Every decision and action is appended as one JSON line. Each entry stores the SHA-256 hash of
the previous entry, so editing or deleting any past line breaks the chain and `verify()` fails.
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path


class AuditLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last = self._tail_hash()

    def _tail_hash(self) -> str:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return "GENESIS"
        last = self.path.read_text().strip().splitlines()[-1]
        return json.loads(last)["hash"]

    def write(self, case_id: str, actor: str, event: str, detail: dict) -> str:
        with self._lock:
            entry = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "case_id": case_id, "actor": actor, "event": event, "detail": detail,
                "prev_hash": self._last,
            }
            entry["hash"] = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
            with open(self.path, "a") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")
            self._last = entry["hash"]
            return entry["hash"]

    def verify(self) -> tuple[bool, int]:
        prev, n = "GENESIS", 0
        if not self.path.exists():
            return True, 0
        for line in self.path.read_text().splitlines():
            e = json.loads(line)
            h = e.pop("hash")
            if e["prev_hash"] != prev or hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest() != h:
                return False, n
            prev, n = h, n + 1
        return True, n
