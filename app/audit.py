"""Append-only audit log as JSON lines. One line per state-changing request,
accepted or refused. Never holds leave reasons or other private fields."""

from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path
from typing import Any


class AuditLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        *,
        action: str,
        from_state: str,
        to_state: str,
        actor: str | None,
        input_text: str | None,
        result: str,
        detail: str = "",
        request_source: str | None = None,
        request_employees: list[str] | None = None,
    ) -> dict[str, Any]:
        entry = {
            "ts": dt.datetime.now().isoformat(timespec="seconds"),
            "action": action,
            "from_state": from_state,
            "to_state": to_state,
            "actor": actor or "unknown",
            "input_text": input_text,
            "result": result,
            "detail": detail,
            # Where the round's request came from: "preset" (prepared demo
            # sentence) or "live" (typed on the spot), and whom it concerns.
            "request_source": request_source,
            "request_employees": request_employees or [],
        }
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def tail(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines[-limit:]] if limit > 0 else []
