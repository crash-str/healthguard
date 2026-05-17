"""K-anonymity engine: generalisation + suppression over a healthcare dataset."""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from data_loader import SENSITIVE_DIRECT_IDS


@dataclass
class AnonymisationResult:
    """Container returned by KAnonymityEngine.anonymise()."""
    anon_df: pd.DataFrame
    original_size: int
    retained_size: int
    suppressed_count: int
    suppression_pct: float
    k: int
    quasi_ids: list[str]
    bin_size: int
    eq_class_sizes: pd.Series
    num_eq_classes: int
    min_class_size: int
    max_class_size: int
    mean_class_size: float
    distinct_qi_combos: int
    billing_mean_raw: float
    billing_mean_anon: float
    billing_mae: float
    compliance_rate: float
    info_loss_pct: float               # % of distinct QI combos lost vs raw

    def summary(self) -> dict:
        return {
            "k": self.k,
            "Records — Original": self.original_size,
            "Records — Retained": self.retained_size,
            "Records — Suppressed": self.suppressed_count,
            "Suppression %": round(self.suppression_pct, 2),
            "Compliance Rate": f"{100 * self.compliance_rate:.1f}%",
            "Equivalence Classes": self.num_eq_classes,
            "Min Class Size": self.min_class_size,
            "Max Class Size": self.max_class_size,
            "Mean Class Size": round(self.mean_class_size, 2),
            "Billing MAE (£)": round(self.billing_mae, 2),
            "Info Loss %": round(self.info_loss_pct, 2),
        }


class KAnonymityEngine:
    """Enforces k-anonymity via generalisation (Age binning) and suppression."""

    def __init__(
        self,
        quasi_ids: list[str] | None = None,
        bin_size: int = 10,
    ):
        self.default_quasi_ids = quasi_ids or [
            "Age_Group", "Gender", "Blood_Type", "Admission_Type"
        ]
        self.default_bin_size = bin_size

    def anonymise(
        self,
        df: pd.DataFrame,
        k: int,
        quasi_ids: list[str] | None = None,
        bin_size: int | None = None,
    ) -> AnonymisationResult:
        """Anonymise df: re-bin Age, suppress small equivalence classes, strip direct IDs."""
        quasi_ids = quasi_ids or self.default_quasi_ids
        bin_size  = bin_size  or self.default_bin_size

        working = self._generalise_age(df.copy(), bin_size)

        billing_raw = (working["Billing_Amount"].mean()
                       if "Billing_Amount" in working.columns else np.nan)

        raw_qi_combos = (working[quasi_ids].drop_duplicates().shape[0]
                         if all(q in working.columns for q in quasi_ids) else 0)

        eq_sizes = self._equivalence_class_sizes(working, quasi_ids)
        mask_keep = eq_sizes >= k

        anon = working[mask_keep].copy()

        anon = anon.drop(
            columns=[c for c in SENSITIVE_DIRECT_IDS if c in anon.columns],
            errors="ignore",
        )

        suppressed    = int((~mask_keep).sum())
        retained      = len(anon)
        original      = len(df)
        supp_pct      = 100 * suppressed / original if original else 0

        eq_after      = self._equivalence_class_sizes(anon, quasi_ids)
        billing_anon  = (anon["Billing_Amount"].mean()
                         if "Billing_Amount" in anon.columns else np.nan)
        billing_mae   = (abs(billing_raw - billing_anon)
                         if not np.isnan(billing_raw) and not np.isnan(billing_anon)
                         else np.nan)

        anon_qi_combos = (anon[quasi_ids].drop_duplicates().shape[0]
                          if all(q in anon.columns for q in quasi_ids) else 0)
        info_loss_pct  = (100 * (raw_qi_combos - anon_qi_combos) / raw_qi_combos
                          if raw_qi_combos else 0)

        compliant_count = int((eq_after >= k).sum()) if len(anon) else 0
        compliance_rate = compliant_count / retained if retained else 1.0

        return AnonymisationResult(
            anon_df          = anon.reset_index(drop=True),
            original_size    = original,
            retained_size    = retained,
            suppressed_count = suppressed,
            suppression_pct  = supp_pct,
            k                = k,
            quasi_ids        = quasi_ids,
            bin_size         = bin_size,
            eq_class_sizes   = eq_after,
            num_eq_classes   = int(eq_after.nunique()) if len(anon) else 0,
            min_class_size   = int(eq_after.min()) if len(anon) else 0,
            max_class_size   = int(eq_after.max()) if len(anon) else 0,
            mean_class_size  = float(eq_after.mean()) if len(anon) else 0.0,
            distinct_qi_combos = anon_qi_combos,
            billing_mean_raw = billing_raw,
            billing_mean_anon= billing_anon,
            billing_mae      = billing_mae,
            compliance_rate  = compliance_rate,
            info_loss_pct    = info_loss_pct,
        )

    def sweep_k(
        self,
        df: pd.DataFrame,
        k_values: list[int],
        quasi_ids: list[str] | None = None,
        bin_size: int | None = None,
    ) -> pd.DataFrame:
        """Run anonymise() across a range of k values and return a summary DataFrame."""
        rows = []
        for k in k_values:
            result = self.anonymise(df, k, quasi_ids, bin_size)
            rows.append(result.summary())
        return pd.DataFrame(rows).set_index("k")

    @staticmethod
    def _generalise_age(df: pd.DataFrame, bin_size: int) -> pd.DataFrame:
        """Re-bins Age into bin_size-year groups, overwriting Age_Group."""
        if "Age" not in df.columns:
            return df
        bins   = list(range(0, 110, bin_size))
        labels = [f"{b}–{b + bin_size - 1}" for b in bins[:-1]]
        df["Age_Group"] = pd.cut(
            df["Age"], bins=bins, labels=labels, right=False
        )
        return df

    @staticmethod
    def _equivalence_class_sizes(
        df: pd.DataFrame,
        quasi_ids: list[str],
    ) -> pd.Series:
        """Returns a Series (same index as df) with each record's equivalence class size."""
        if df.empty or not all(q in df.columns for q in quasi_ids):
            return pd.Series(0, index=df.index)
        return df.groupby(quasi_ids, observed=True)[quasi_ids[0]].transform("count")

    def check_compliance(
        self,
        df: pd.DataFrame,
        k: int,
        quasi_ids: list[str] | None = None,
    ) -> dict:
        """Quick compliance check without suppression."""
        quasi_ids = quasi_ids or self.default_quasi_ids
        eq = self._equivalence_class_sizes(df, quasi_ids)
        violations = int((eq < k).sum())
        return {
            "k": k,
            "total": len(df),
            "compliant": len(df) - violations,
            "violations": violations,
            "is_k_anonymous": violations == 0,
            "min_class": int(eq.min()) if len(df) else 0,
        }
