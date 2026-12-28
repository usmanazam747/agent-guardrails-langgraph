"""Audit entries: what happened, when, and for which user. Optionally appended to a JSONL file."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class Audit:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None

    def record(self, user: str, event: str, **details: Any) -> dict[str, Any]:
        """Build one entry and, if a file is set, write it before returning. A failed write raises,
        so an approval that cannot be logged never leads to an action."""
        at = datetime.now(UTC).isoformat(timespec="seconds")
        entry = {"at": at, "user": user, "event": event, **details}
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return entry
