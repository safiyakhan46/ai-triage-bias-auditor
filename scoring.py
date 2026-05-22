"""
scoring.py
----------
Triage scoring logic, adapted from the HMG CareCommand algorithm.
Can score individual patients or a full DataFrame.

Score: 0-100 (higher = higher acuity)
Components:
  - Vital deviation from clinical normals (40%)
  - Vital instability (30%)
  - Data completeness (30%)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional


# Clinical normal ranges (mean, acceptable_deviation)
NORMAL_VITALS = {
    "hr":   {"normal": 75,    "range": (60, 100),   "weight": 0.25},
    "rr":   {"normal": 16,    "range": (12, 20),    "weight": 0.25},
    "spo2": {"normal": 98,    "range": (95, 100),   "weight": 0.30},
    "temp": {"normal": 37.0,  "range": (36.1, 37.9),"weight": 0.10},
    "sbp":  {"normal": 120,   "range": (90, 140),   "weight": 0.10},
}


@dataclass
class VitalSigns:
    """Single patient vital signs snapshot."""
    hr:   Optional[float] = None   # Heart rate (bpm)
    rr:   Optional[float] = None   # Respiratory rate (breaths/min)
    spo2: Optional[float] = None   # Oxygen saturation (%)
    temp: Optional[float] = None   # Temperature (°C)
    sbp:  Optional[float] = None   # Systolic blood pressure (mmHg)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


def score_vitals(vitals: VitalSigns) -> dict:
    """
    Score a single patient's vitals.
    Returns score (0-100), risk band, and per-vital breakdown.
    """
    v = vitals.to_dict()
    total_weight = 0
    deviation_score = 0
    breakdown = {}

    for vital, cfg in NORMAL_VITALS.items():
        if vital not in v:
            continue

        val = v[vital]
        norm = cfg["normal"]
        lo, hi = cfg["range"]
        w = cfg["weight"]
        total_weight += w

        # Deviation from normal, normalised 0-1
        if val < lo:
            dev = (lo - val) / lo
        elif val > hi:
            dev = (val - hi) / hi
        else:
            dev = 0

        dev_clipped = min(dev, 1.0)
        deviation_score += w * dev_clipped

        breakdown[vital] = {
            "value": val,
            "normal_range": f"{lo}–{hi}",
            "deviation": round(dev_clipped * 100, 1),
            "flagged": val < lo or val > hi
        }

    if total_weight == 0:
        return {"score": None, "risk_band": "Unknown", "breakdown": {}}

    # Normalise for missing vitals
    normalised = deviation_score / total_weight
    completeness_penalty = 1 - (total_weight / sum(c["weight"] for c in NORMAL_VITALS.values()))

    raw = 0.70 * normalised + 0.30 * completeness_penalty
    score = round(min(raw * 100, 100), 1)

    return {
        "score": score,
        "risk_band": _risk_band(score),
        "breakdown": breakdown,
        "completeness": round((1 - completeness_penalty) * 100, 1)
    }


def _risk_band(score: float) -> str:
    if score <= 25:   return "Low"
    if score <= 50:   return "Moderate"
    if score <= 75:   return "High"
    return "Critical"


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score a DataFrame with columns: hr_mean, rr_mean, spo2_mean, temp_mean, sbp_mean.
    Adds triage_score and risk_band columns.
    """
    df = df.copy()

    col_map = {
        "hr_mean": "hr", "rr_mean": "rr", "spo2_mean": "spo2",
        "temp_mean": "temp", "sbp_mean": "sbp"
    }

    scores = []
    for _, row in df.iterrows():
        vitals = VitalSigns(**{
            v: row[c] for c, v in col_map.items()
            if c in row.index and pd.notna(row[c])
        })
        result = score_vitals(vitals)
        scores.append(result.get("score"))

    df["triage_score"] = scores
    df["risk_band"] = df["triage_score"].apply(
        lambda s: _risk_band(s) if pd.notna(s) else "Unknown"
    )

    return df


if __name__ == "__main__":
    # Quick test
    test = VitalSigns(hr=110, rr=24, spo2=91, temp=38.5, sbp=85)
    result = score_vitals(test)
    print(f"Score: {result['score']} | Band: {result['risk_band']}")
    print("Breakdown:")
    for vital, info in result["breakdown"].items():
        flag = "⚠️" if info["flagged"] else "✓"
        print(f"  {flag} {vital}: {info['value']} (normal {info['normal_range']})")
