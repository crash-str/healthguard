"""Role-aware governance engine that evaluates queries against a prioritised policy set."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any


ROLE_PERMISSIONS: dict[str, set[str]] = {
    "analyst":    {"aggregate", "filter", "visualise"},
    "researcher": {"aggregate", "filter", "visualise", "compare"},
    "auditor":    {"view_audit"},
    "admin":      {"aggregate", "filter", "visualise", "compare",
                   "configure", "view_audit"},
}

DIRECT_IDENTIFIERS = {"Name", "Doctor", "Room_Number", "Hospital",
                      "Date_of_Admission", "Discharge_Date"}

QUASI_IDENTIFIERS  = {"Age_Group", "Gender", "Blood_Type", "Admission_Type"}


@dataclass
class GovernanceDecision:
    allowed: bool
    policy_id: str
    policy_name: str
    reason: str
    remediation: str
    role: str
    operation: str
    params: dict[str, Any]

    def to_dict(self) -> dict:
        return {
            "allowed":      self.allowed,
            "policy_id":    self.policy_id,
            "policy_name":  self.policy_name,
            "reason":       self.reason,
            "remediation":  self.remediation,
            "role":         self.role,
            "operation":    self.operation,
        }


class PolicyEngine:
    """
    Evaluates queries against 9 ordered governance policies (P01–P09).
    First matching denial wins; all passing returns an ALLOW decision.
    """

    def __init__(self, k: int = 3):
        self.k = k

    def evaluate(
        self,
        operation: str,
        role: str,
        params: dict[str, Any],
        dataset_ready: bool = True,
    ) -> GovernanceDecision:
        ctx = dict(
            operation    = operation,
            role         = role.lower(),
            params       = params,
            dataset_ready= dataset_ready,
        )

        for policy in self._policies():
            decision = policy(ctx)
            if decision is not None:
                return decision

        return GovernanceDecision(
            allowed      = True,
            policy_id    = "P00",
            policy_name  = "All Policies Passed",
            reason       = f"Query permitted for role '{role}'.",
            remediation  = "",
            role         = role,
            operation    = operation,
            params       = params,
        )

    def _policies(self):
        return [
            self._p01_row_level_access,
            self._p02_sensitive_column,
            self._p03_raw_age,
            self._p04_small_cohort,
            self._p05_combination_risk,
            self._p06_role_permission,
            self._p07_unaggregated_export,
            self._p08_dataset_not_ready,
            self._p09_min_record_count,
        ]

    def _deny(self, pid, name, reason, remediation, ctx) -> GovernanceDecision:
        return GovernanceDecision(
            allowed      = False,
            policy_id    = pid,
            policy_name  = name,
            reason       = reason,
            remediation  = remediation,
            role         = ctx["role"],
            operation    = ctx["operation"],
            params       = ctx["params"],
        )

    def _allow(self, pid, name, reason, ctx) -> GovernanceDecision:
        return GovernanceDecision(
            allowed      = True,
            policy_id    = pid,
            policy_name  = name,
            reason       = reason,
            remediation  = "",
            role         = ctx["role"],
            operation    = ctx["operation"],
            params       = ctx["params"],
        )

    def _p01_row_level_access(self, ctx) -> GovernanceDecision | None:
        if ctx["operation"] in ("row_access", "record_lookup", "export_raw"):
            return self._deny(
                "P01", "Row-Level Access Prohibition",
                "Individual patient record access is unconditionally prohibited "
                "under the data governance policy. All queries must be aggregate.",
                "Use an aggregate operation such as 'count', 'mean', or 'sum' "
                "grouped by a quasi-identifier.",
                ctx,
            )

    def _p02_sensitive_column(self, ctx) -> GovernanceDecision | None:
        col = ctx["params"].get("column", "")
        grp = ctx["params"].get("group_by", "")
        for field in [col, grp]:
            if field in DIRECT_IDENTIFIERS:
                return self._deny(
                    "P02", "Direct Identifier Access Blocked",
                    f"Column '{field}' is a direct identifier (Name, Doctor, "
                    f"Room Number, etc.) and may not be used in any query.",
                    f"Remove '{field}' from your query. Use quasi-identifiers "
                    f"such as Age_Group, Gender, Blood_Type, or Admission_Type.",
                    ctx,
                )

    def _p03_raw_age(self, ctx) -> GovernanceDecision | None:
        grp = ctx["params"].get("group_by", "")
        col = ctx["params"].get("column", "")
        if "Age" in [grp, col] and grp != "Age_Group":
            return self._deny(
                "P03", "Raw Age Quasi-Identifier Violation",
                "Grouping or filtering on raw 'Age' creates unique equivalence "
                "classes and violates k-anonymity. Exact ages are quasi-identifiers.",
                "Replace 'Age' with 'Age_Group' (e.g., '30–39') to use the "
                "generalised form that satisfies k-anonymity.",
                ctx,
            )

    def _p04_small_cohort(self, ctx) -> GovernanceDecision | None:
        result_size = ctx["params"].get("result_group_size", None)
        if result_size is not None and result_size < self.k:
            return self._deny(
                "P04", "Small Cohort Privacy Threshold",
                f"The query result group contains only {result_size} records, "
                f"which is below the minimum cohort size of k={self.k}. "
                f"Releasing this result risks re-identification.",
                f"Broaden the filter or increase the grouping to ensure at "
                f"least {self.k} records appear in every result cell.",
                ctx,
            )

    def _p05_combination_risk(self, ctx) -> GovernanceDecision | None:
        filters = ctx["params"].get("active_filters", [])
        qi_filters = [f for f in filters if f in QUASI_IDENTIFIERS]
        if len(qi_filters) >= 3:
            return self._deny(
                "P05", "Quasi-Identifier Combination Risk",
                f"The query applies {len(qi_filters)} simultaneous quasi-identifier "
                f"filters ({', '.join(qi_filters)}). Combining 3 or more QIs "
                f"creates highly specific cohorts that risk re-identification even "
                f"in an anonymised dataset.",
                "Reduce the number of simultaneous QI filters to fewer than 3, "
                "or consult the data governance officer for a special-purpose "
                "research request.",
                ctx,
            )

    def _p06_role_permission(self, ctx) -> GovernanceDecision | None:
        role = ctx["role"]
        operation = ctx["operation"]
        permitted = ROLE_PERMISSIONS.get(role, set())
        if operation not in permitted:
            return self._deny(
                "P06", "Role Permission Denied",
                f"Role '{role}' does not have permission to perform "
                f"operation '{operation}'. Permitted operations: "
                f"{', '.join(sorted(permitted)) or 'none'}.",
                f"Request elevation to a role with '{operation}' permissions, "
                f"or choose an operation your role permits.",
                ctx,
            )

    def _p07_unaggregated_export(self, ctx) -> GovernanceDecision | None:
        if ctx["operation"] == "export" and not ctx["params"].get("is_aggregate", False):
            return self._deny(
                "P07", "Unaggregated Export Prohibited",
                "Exporting unaggregated patient-level data is prohibited for "
                "all roles regardless of anonymisation status.",
                "Export only aggregate summary tables. Use the 'Download Audit Log' "
                "feature for compliance records.",
                ctx,
            )

    def _p08_dataset_not_ready(self, ctx) -> GovernanceDecision | None:
        if not ctx["dataset_ready"] and ctx["operation"] != "view_audit":
            return self._deny(
                "P08", "Anonymised Dataset Not Available",
                "No anonymised dataset has been generated yet. Queries cannot "
                "execute until k-anonymity has been applied to the source data.",
                "Navigate to the 'Dataset & Anonymisation' tab, choose a k value, "
                "and click 'Apply K-Anonymity' before submitting queries.",
                ctx,
            )

    def _p09_min_record_count(self, ctx) -> GovernanceDecision | None:
        total = ctx["params"].get("total_records", None)
        if total is not None and total < 50:
            return self._deny(
                "P09", "Insufficient Dataset Size",
                f"The dataset contains only {total} records after anonymisation. "
                f"Aggregate queries over very small datasets can still leak "
                f"individual-level information.",
                "Load a larger dataset (minimum 50 records recommended) or "
                "reduce k to retain more records.",
                ctx,
            )
