"""Privacy-aware query execution layer with policy checks and small-cell suppression."""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Any

from policy_engine import PolicyEngine, GovernanceDecision
from logger import AuditLogger


@dataclass
class QueryResult:
    success: bool
    data: pd.DataFrame | None
    decision: GovernanceDecision
    suppressed_cells: int
    message: str


class QueryEngine:
    """Executes aggregate queries over an anonymised dataset, gated by the policy engine."""

    AGG_FUNCTIONS = {
        "mean":   "mean",
        "median": "median",
        "sum":    "sum",
        "count":  "count",
        "min":    "min",
        "max":    "max",
    }

    def __init__(
        self,
        k: int,
        policy_engine: PolicyEngine,
        logger: AuditLogger,
    ):
        self.k = k
        self.policy = policy_engine
        self.logger = logger

    def run(
        self,
        anon_df: pd.DataFrame | None,
        role: str,
        group_by: str,
        column: str,
        agg_func: str = "mean",
        active_filters: list[str] | None = None,
        filter_values: dict[str, str] | None = None,
    ) -> QueryResult:
        """Execute a grouped aggregate query with governance checks and cell suppression."""
        active_filters = active_filters or []
        filter_values  = filter_values  or {}

        total_records = len(anon_df) if anon_df is not None else None

        params = {
            "group_by":      group_by,
            "column":        column,
            "agg_func":      agg_func,
            "active_filters": active_filters,
            "total_records": total_records,
            "is_aggregate":  True,
        }

        decision = self.policy.evaluate(
            operation     = "aggregate",
            role          = role,
            params        = params,
            dataset_ready = anon_df is not None,
        )

        if not decision.allowed:
            self.logger.log(
                role=role, operation="aggregate", params=params,
                allowed=False,
                policy_id=decision.policy_id,
                policy_name=decision.policy_name,
                reason=decision.reason,
            )
            return QueryResult(
                success=False, data=None, decision=decision,
                suppressed_cells=0, message=decision.reason,
            )

        if group_by not in anon_df.columns:
            msg = f"Column '{group_by}' not found in anonymised dataset."
            self._log_denied(role, params, "P_COL", "Column Not Found", msg)
            return self._fail(msg, decision)

        if column not in anon_df.columns:
            msg = f"Column '{column}' not found in anonymised dataset."
            self._log_denied(role, params, "P_COL", "Column Not Found", msg)
            return self._fail(msg, decision)

        func_name = self.AGG_FUNCTIONS.get(agg_func, "mean")

        working = anon_df.copy()
        for col, val in filter_values.items():
            if col in working.columns and val and val != "All":
                working = working[working[col].astype(str) == str(val)]

        if working.empty:
            msg = "No records match the applied filters."
            self._log_denied(role, params, "P_EMPTY", "Empty Result Set", msg)
            return self._fail(msg, decision)

        grp = working.groupby(group_by, observed=True)
        counts = grp[column].count().rename("_count")

        if func_name == "count":
            result = counts.reset_index().rename(columns={"_count": "count"})
            result_col = "count"
        else:
            agg_vals = grp[column].agg(func_name).rename(agg_func)
            result = pd.concat([counts, agg_vals], axis=1).reset_index()
            result_col = agg_func

        # suppress cells where group size is below k
        before = len(result)
        result = result[result["_count"] >= self.k].copy()
        suppressed_cells = before - len(result)

        if suppressed_cells > 0:
            note = (f"{suppressed_cells} result cell(s) suppressed "
                    f"(group size < k={self.k})")
        else:
            note = ""

        if result_col in result.columns and result_col != "count":
            result[result_col] = result[result_col].round(2)

        result = result.drop(columns=["_count"], errors="ignore")

        self.logger.log(
            role=role, operation="aggregate", params=params,
            allowed=True,
            policy_id=decision.policy_id,
            policy_name=decision.policy_name,
            reason=decision.reason,
            result_rows=len(result),
            notes=note,
        )

        return QueryResult(
            success=True,
            data=result,
            decision=decision,
            suppressed_cells=suppressed_cells,
            message=note or f"Query executed successfully — {len(result)} groups returned.",
        )

    def try_row_access(self, role: str) -> QueryResult:
        """Explicit row-level access attempt — always denied."""
        params = {"is_aggregate": False}
        decision = self.policy.evaluate("row_access", role, params, True)
        self.logger.log(
            role=role, operation="row_access", params=params,
            allowed=False,
            policy_id=decision.policy_id,
            policy_name=decision.policy_name,
            reason=decision.reason,
        )
        return QueryResult(
            success=False, data=None, decision=decision,
            suppressed_cells=0, message=decision.reason,
        )

    def _log_denied(self, role, params, pid, pname, reason):
        self.logger.log(
            role=role, operation="aggregate", params=params,
            allowed=False, policy_id=pid,
            policy_name=pname, reason=reason,
        )

    @staticmethod
    def _fail(msg, decision) -> QueryResult:
        return QueryResult(
            success=False, data=None, decision=decision,
            suppressed_cells=0, message=msg,
        )
