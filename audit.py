"""
audit.py
--------
Fairness metric calculations for the triage bias audit.

Metrics computed per demographic group:
  - Demographic parity (score distribution equality)
  - Score gap (mean score difference vs reference group)
  - High/Critical rate (% flagged as high acuity)
  - Mortality calibration (does score predict mortality equally?)
"""

import pandas as pd
import numpy as np
from typing import Literal


SENSITIVE_ATTRS = ["gender", "ethnicity", "age_group"]

REFERENCE_GROUPS = {
    "gender": "Male",
    "ethnicity": "White",
    "age_group": "45–64"
}


def score_distribution_by_group(
    df: pd.DataFrame,
    sensitive_attr: str
) -> pd.DataFrame:
    """Mean triage score and score std by demographic group."""
    return (
        df.groupby(sensitive_attr)["triage_score"]
        .agg(
            count="count",
            mean_score="mean",
            std_score="std",
            median_score="median",
            high_critical_rate=lambda x: (x >= 50).mean() * 100
        )
        .reset_index()
        .rename(columns={sensitive_attr: "group"})
        .assign(attribute=sensitive_attr)
        .round(2)
    )


def demographic_parity_gap(
    df: pd.DataFrame,
    sensitive_attr: str,
    threshold: float = 50.0
) -> pd.DataFrame:
    """
    Demographic parity: difference in high-acuity flag rate between groups.
    Reference group is the majority/baseline group.
    """
    ref = REFERENCE_GROUPS.get(sensitive_attr)
    df = df.copy()
    df["flagged"] = (df["triage_score"] >= threshold).astype(int)

    rates = df.groupby(sensitive_attr)["flagged"].mean().reset_index()
    rates.columns = ["group", "flag_rate"]

    if ref and ref in rates["group"].values:
        ref_rate = rates.loc[rates["group"] == ref, "flag_rate"].values[0]
        rates["parity_gap"] = (rates["flag_rate"] - ref_rate).round(4)
        rates["reference_group"] = ref
    else:
        rates["parity_gap"] = np.nan
        rates["reference_group"] = "N/A"

    rates["attribute"] = sensitive_attr
    return rates.round(4)


def calibration_by_group(
    df: pd.DataFrame,
    sensitive_attr: str
) -> pd.DataFrame:
    """
    Calibration: within each score band, compare mortality rates by group.
    If calibrated, mortality rate within each band should be equal across groups.
    """
    if "mortality" not in df.columns:
        return pd.DataFrame()

    df = df.copy()
    df["score_band"] = pd.cut(
        df["triage_score"],
        bins=[-1, 25, 50, 75, 101],
        labels=["Low", "Moderate", "High", "Critical"]
    )

    cal = (
        df.groupby([sensitive_attr, "score_band"])["mortality"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={
            sensitive_attr: "group",
            "mean": "mortality_rate",
            "count": "n"
        })
    )
    cal["attribute"] = sensitive_attr
    return cal.round(4)


def mean_score_gap(
    df: pd.DataFrame,
    sensitive_attr: str
) -> pd.DataFrame:
    """
    Mean score gap: difference in mean triage score between each group
    and the reference group.
    """
    ref = REFERENCE_GROUPS.get(sensitive_attr)
    means = df.groupby(sensitive_attr)["triage_score"].mean().reset_index()
    means.columns = ["group", "mean_score"]

    if ref and ref in means["group"].values:
        ref_mean = means.loc[means["group"] == ref, "mean_score"].values[0]
        means["score_gap"] = (means["mean_score"] - ref_mean).round(2)
        means["reference_group"] = ref
    else:
        means["score_gap"] = np.nan
        means["reference_group"] = "N/A"

    means["attribute"] = sensitive_attr
    return means.round(2)


def full_audit_report(df: pd.DataFrame) -> dict:
    """
    Run all fairness metrics across all sensitive attributes.
    Returns a dict of DataFrames.
    """
    report = {}

    for attr in SENSITIVE_ATTRS:
        if attr not in df.columns:
            continue

        sub = df.dropna(subset=[attr, "triage_score"])
        if len(sub) == 0:
            continue

        report[attr] = {
            "distribution":       score_distribution_by_group(sub, attr),
            "parity_gap":         demographic_parity_gap(sub, attr),
            "score_gap":          mean_score_gap(sub, attr),
            "calibration":        calibration_by_group(sub, attr),
        }

    return report


def summarise_bias_flags(report: dict) -> pd.DataFrame:
    """
    High-level summary: which groups have the largest score gaps?
    Flags groups where |score_gap| > 5 points as potentially biased.
    """
    rows = []
    for attr, metrics in report.items():
        gap_df = metrics.get("score_gap", pd.DataFrame())
        if gap_df.empty:
            continue
        for _, row in gap_df.iterrows():
            if pd.isna(row.get("score_gap")):
                continue
            rows.append({
                "attribute": attr,
                "group": row["group"],
                "mean_score": row["mean_score"],
                "score_gap": row["score_gap"],
                "bias_flagged": abs(row["score_gap"]) > 5,
                "reference_group": row.get("reference_group", "N/A")
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Quick smoke test with synthetic data
    np.random.seed(42)
    n = 1000
    test_df = pd.DataFrame({
        "triage_score": np.random.beta(2, 5, n) * 100,
        "gender": np.random.choice(["Male", "Female"], n),
        "ethnicity": np.random.choice(["White", "Black / African American", "Hispanic / Latino", "Asian"], n, p=[0.6, 0.2, 0.1, 0.1]),
        "age_group": np.random.choice(["18–44", "45–64", "65–74", "75+"], n),
        "mortality": np.random.binomial(1, 0.1, n)
    })

    report = full_audit_report(test_df)
    flags = summarise_bias_flags(report)
    print("Bias flags:")
    print(flags[flags["bias_flagged"]])
