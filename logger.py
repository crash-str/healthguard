"""In-memory audit logger for HealthGuard — stores query decisions and system events."""

from __future__ import annotations
import datetime
import uuid
import pandas as pd
from typing import Any


class AuditLogger:
    """Session-scoped audit log stored in Streamlit session_state."""

    COLUMNS = [
        "timestamp", "session_id", "role", "operation",
        "group_by", "metric", "column", "active_filters",
        "allowed", "policy_id", "policy_name", "reason",
        "result_rows", "notes",
    ]

    def __init__(self, session_id: str | None = None):
        self.session_id = session_id or str(uuid.uuid4())[:8]
        self._records: list[dict] = []

    def log(
        self,
        role: str,
        operation: str,
        params: dict[str, Any],
        allowed: bool,
        policy_id: str,
        policy_name: str,
        reason: str,
        result_rows: int | None = None,
        notes: str = "",
    ) -> None:
        self._records.append({
            "timestamp":      datetime.datetime.now().isoformat(timespec="seconds"),
            "session_id":     self.session_id,
            "role":           role,
            "operation":      operation,
            "group_by":       params.get("group_by", ""),
            "metric":         params.get("agg_func", params.get("metric", "")),
            "column":         params.get("column", ""),
            "active_filters": str(params.get("active_filters", [])),
            "allowed":        allowed,
            "policy_id":      policy_id,
            "policy_name":    policy_name,
            "reason":         reason[:200],
            "result_rows":    result_rows if result_rows is not None else "",
            "notes":          notes,
        })

    def log_system(self, event: str, notes: str = "") -> None:
        """Log a non-query system event (e.g., dataset loaded, k changed)."""
        self._records.append({
            "timestamp":      datetime.datetime.now().isoformat(timespec="seconds"),
            "session_id":     self.session_id,
            "role":           "system",
            "operation":      event,
            "group_by":       "",
            "metric":         "",
            "column":         "",
            "active_filters": "",
            "allowed":        True,
            "policy_id":      "SYS",
            "policy_name":    "System Event",
            "reason":         notes[:200],
            "result_rows":    "",
            "notes":          notes,
        })

    def to_dataframe(self) -> pd.DataFrame:
        if not self._records:
            return pd.DataFrame(columns=self.COLUMNS)
        return pd.DataFrame(self._records)[self.COLUMNS]

    def to_csv(self) -> str:
        return self.to_dataframe().to_csv(index=False)

    def clear(self) -> None:
        self._records.clear()

    def count(self) -> int:
        return len(self._records)

    def allowed_count(self) -> int:
        return sum(1 for r in self._records if r["allowed"] is True)

    def denied_count(self) -> int:
        return sum(1 for r in self._records if r["allowed"] is False)
