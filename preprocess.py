"""
preprocess.py
-------------
Loads and cleans MIMIC-III data for the triage bias audit.

Required files in data/raw/:
  - PATIENTS.csv
  - ADMISSIONS.csv
  - ICUSTAYS.csv
  - CHARTEVENTS.csv

Run:
  python src/preprocess.py
Output: data/processed/cohort.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np

RAW       = Path(__file__).parent / "data" / "raw"
PROCESSED = Path(__file__).parent / "data" / "processed"

# MIMIC-III CHARTEVENTS item IDs for each vital sign
# Each vital has two IDs — one from CareVue, one from MetaVision (both systems used in MIMIC)
VITAL_ITEMS = {
    "hr":   [211,    220045],   # Heart rate
    "rr":   [618,    220210],   # Respiratory rate
    "spo2": [646,    220277],   # SpO2
    "temp": [676,    223762],   # Temperature (Celsius)
    "sbp":  [51,     220179],   # Systolic BP
}

VITAL_BOUNDS = {
    "hr":   (20,  300),
    "rr":   (4,   60),
    "spo2": (50,  100),
    "temp": (25,  45),
    "sbp":  (40,  300),
}

ETHNICITY_MAP = {
    "white":                              "White",
    "white - russian":                    "White",
    "white - other european":             "White",
    "white - brazilian":                  "White",
    "white - eastern european":           "White",
    "black/african american":             "Black / African American",
    "black/cape verdean":                 "Black / African American",
    "black/haitian":                      "Black / African American",
    "black/african":                      "Black / African American",
    "hispanic or latino":                 "Hispanic / Latino",
    "hispanic/latino - puerto rican":     "Hispanic / Latino",
    "hispanic/latino - dominican":        "Hispanic / Latino",
    "hispanic/latino - guatemalan":       "Hispanic / Latino",
    "hispanic/latino - cuban":            "Hispanic / Latino",
    "hispanic/latino - salvadoran":       "Hispanic / Latino",
    "hispanic/latino - mexican":          "Hispanic / Latino",
    "asian":                              "Asian",
    "asian - chinese":                    "Asian",
    "asian - asian indian":               "Asian",
    "asian - vietnamese":                 "Asian",
    "asian - filipino":                   "Asian",
    "asian - cambodian":                  "Asian",
    "asian - other":                      "Asian",
    "american indian/alaska native":      "Native American",
    "unknown/not specified":              "Other / Unknown",
    "unable to obtain":                   "Other / Unknown",
    "patient declined to answer":         "Other / Unknown",
    "other":                              "Other / Unknown",
    "multi race ethnicity":               "Other / Unknown",
    "portuguese":                         "Other / Unknown",
    "middle eastern":                     "Other / Unknown",
    "native hawaiian or other pacific islander": "Other / Unknown",
}


# ── Loaders ──────────────────────────────────────────────────────────────────

def load_patients() -> pd.DataFrame:
    """PATIENTS.csv → gender, date of birth, mortality."""
    print("  Loading PATIENTS.csv...")
    df = pd.read_csv(RAW / "PATIENTS.csv", low_memory=False)
    df.columns = df.columns.str.lower()

    df = df[["subject_id", "gender", "dob", "dod", "expire_flag"]].copy()

    df["gender"] = df["gender"].str.strip().map({"M": "Male", "F": "Female"}).fillna("Unknown")
    df["dob"]    = pd.to_datetime(df["dob"], errors="coerce")
    df["dod"]    = pd.to_datetime(df["dod"], errors="coerce")
    df["mortality"] = df["expire_flag"].fillna(0).astype(int)

    print(f"    {len(df):,} patients")
    return df


def load_admissions() -> pd.DataFrame:
    """ADMISSIONS.csv → ethnicity, hospital outcome."""
    print("  Loading ADMISSIONS.csv...")
    df = pd.read_csv(RAW / "ADMISSIONS.csv", low_memory=False)
    df.columns = df.columns.str.lower()

    df = df[["subject_id", "hadm_id", "ethnicity", "admittime", "dischtime",
             "hospital_expire_flag", "diagnosis"]].copy()

    # Standardise ethnicity
    df["ethnicity"] = (
        df["ethnicity"]
        .str.strip()
        .str.lower()
        .map(ETHNICITY_MAP)
        .fillna("Other / Unknown")
    )

    df["admittime"] = pd.to_datetime(df["admittime"], errors="coerce")
    df["dischtime"] = pd.to_datetime(df["dischtime"], errors="coerce")

    print(f"    {len(df):,} admissions")
    return df


def load_icustays() -> pd.DataFrame:
    """ICUSTAYS.csv → ICU stay IDs and length of stay."""
    print("  Loading ICUSTAYS.csv...")
    df = pd.read_csv(RAW / "ICUSTAYS.csv", low_memory=False)
    df.columns = df.columns.str.lower()

    df = df[["subject_id", "hadm_id", "icustay_id", "intime", "outtime", "los"]].copy()
    df["intime"]  = pd.to_datetime(df["intime"],  errors="coerce")
    df["outtime"] = pd.to_datetime(df["outtime"], errors="coerce")

    # los is in days — convert to hours for consistency
    df["icu_los_hours"] = (df["los"] * 24).round(1)

    print(f"    {len(df):,} ICU stays")
    return df


def load_vitals(icustay_ids: pd.Series) -> pd.DataFrame:
    """
    CHARTEVENTS.csv → per-stay vital sign summary.
    Filters to relevant item IDs, clips outliers, aggregates mean/std per stay.
    Returns one row per icustay_id.
    """
    print("  Loading CHARTEVENTS.csv (this may take a moment)...")

    # All item IDs we care about
    all_item_ids = [iid for ids in VITAL_ITEMS.values() for iid in ids]

    # Read in chunks — CHARTEVENTS is large even in the demo
    chunks = []
    for chunk in pd.read_csv(
        RAW / "CHARTEVENTS.csv",
        usecols=lambda x: x.upper() in ["ICUSTAY_ID", "ITEMID", "VALUENUM"],
        chunksize=500_000,
        low_memory=False
    ):
        chunk.columns = chunk.columns.str.lower()
        chunk = chunk[
            chunk["itemid"].isin(all_item_ids) &
            chunk["icustay_id"].isin(icustay_ids)
        ]
        if len(chunk) > 0:
            chunks.append(chunk)

    if not chunks:
        print("    ⚠️  No matching vitals found — check item IDs or ICU stay IDs")
        return pd.DataFrame({"icustay_id": icustay_ids})

    ce = pd.concat(chunks, ignore_index=True)
    print(f"    {len(ce):,} vital measurements found")

    # Map itemid → vital name
    item_to_vital = {
        iid: vital
        for vital, ids in VITAL_ITEMS.items()
        for iid in ids
    }
    ce["vital"] = ce["itemid"].map(item_to_vital)

    # Clip physiologically impossible values
    for vital, (lo, hi) in VITAL_BOUNDS.items():
        mask = ce["vital"] == vital
        ce.loc[mask, "valuenum"] = ce.loc[mask, "valuenum"].where(
            ce.loc[mask, "valuenum"].between(lo, hi)
        )

    # Pivot: aggregate mean + std per stay per vital
    agg = (
        ce.groupby(["icustay_id", "vital"])["valuenum"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    # Reshape to wide format: one row per icustay_id
    mean_wide = agg.pivot(index="icustay_id", columns="vital", values="mean")
    std_wide  = agg.pivot(index="icustay_id", columns="vital", values="std")
    cnt_wide  = agg.pivot(index="icustay_id", columns="vital", values="count")

    mean_wide.columns = [f"{c}_mean" for c in mean_wide.columns]
    std_wide.columns  = [f"{c}_std"  for c in std_wide.columns]
    cnt_wide.columns  = [f"{c}_count" for c in cnt_wide.columns]

    vitals_wide = mean_wide.join(std_wide).join(cnt_wide).reset_index()
    vitals_wide["vital_count"] = agg.groupby("icustay_id")["count"].sum().values

    print(f"    {len(vitals_wide):,} stays with vitals")
    return vitals_wide


# ── Triage scoring ────────────────────────────────────────────────────────────

def compute_triage_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 0–100 triage severity score.
    Components: vital deviation (40%) + instability (30%) + completeness (30%)
    Higher = more severe.
    """
    normal  = {"hr": 75, "rr": 16, "spo2": 98, "temp": 37.0, "sbp": 120}
    weights = {"hr": 0.25, "rr": 0.25, "spo2": 0.30, "temp": 0.10, "sbp": 0.10}

    deviation_score   = pd.Series(0.0, index=df.index)
    instability_score = pd.Series(0.0, index=df.index)

    for vital, norm in normal.items():
        mean_col = f"{vital}_mean"
        std_col  = f"{vital}_std"
        w        = weights[vital]

        if mean_col in df.columns:
            dev      = (df[mean_col] - norm).abs()
            norm_dev = (dev / (norm * 0.5)).clip(0, 2) / 2
            deviation_score += w * norm_dev

            if std_col in df.columns:
                norm_instab    = (df[std_col] / (norm * 0.2)).clip(0, 2) / 2
                instability_score += w * norm_instab

    completeness       = (df["vital_count"].clip(0, 100) / 100) if "vital_count" in df.columns else 0.5
    completeness_score = 1 - completeness

    raw = 0.40 * deviation_score + 0.30 * instability_score + 0.30 * completeness_score
    df["triage_score"] = (raw * 100).clip(0, 100).round(1)
    df["risk_band"]    = pd.cut(
        df["triage_score"],
        bins=[-1, 25, 50, 75, 101],
        labels=["Low", "Moderate", "High", "Critical"]
    )
    return df


# ── Age computation ───────────────────────────────────────────────────────────

def compute_age(patients: pd.DataFrame, icustays: pd.DataFrame) -> pd.DataFrame:
    """
    MIMIC-III shifts dates for privacy — ages > 89 become ~300.
    We cap at 90 and bin into clinical groups.
    """
    merged = icustays.merge(patients[["subject_id", "dob"]], on="subject_id", how="left")
    merged["age"] = (
        (merged["intime"] - merged["dob"]).dt.days / 365.25
    ).round(1)

    # Cap privacy-shifted ages
    merged["age"] = merged["age"].apply(lambda x: min(x, 90) if pd.notna(x) else x)

    merged["age_group"] = pd.cut(
        merged["age"],
        bins=[0, 17, 44, 64, 74, 120],
        labels=["<18", "18–44", "45–64", "65–74", "75+"]
    )
    return merged[["icustay_id", "age", "age_group"]]


# ── Main pipeline ─────────────────────────────────────────────────────────────

def build_cohort() -> pd.DataFrame:
    """Full pipeline: load → merge → score → save."""
    print("\n── MIMIC-III Preprocessing Pipeline ──\n")

    patients   = load_patients()
    admissions = load_admissions()
    icustays   = load_icustays()

    # Compute age from DOB + ICU admission time
    print("  Computing ages...")
    age_df = compute_age(patients, icustays)
    icustays = icustays.merge(age_df, on="icustay_id", how="left")

    # Load vitals
    vitals = load_vitals(icustays["icustay_id"])

    # Merge everything
    print("\n  Merging tables...")
    cohort = icustays.merge(
        patients[["subject_id", "gender", "mortality"]],
        on="subject_id", how="left"
    ).merge(
        admissions[["subject_id", "hadm_id", "ethnicity"]],
        on=["subject_id", "hadm_id"], how="left"
    ).merge(
        vitals, on="icustay_id", how="left"
    )

    # Fill missing ethnicity
    cohort["ethnicity"] = cohort["ethnicity"].fillna("Other / Unknown")

    # Compute triage scores
    print("  Computing triage scores...")
    cohort = compute_triage_score(cohort)

    # Save
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "cohort.csv"
    cohort.to_csv(out, index=False)

    print(f"\n✅ Done — {len(cohort):,} ICU stays saved to {out}")
    print(f"   Columns: {cohort.columns.tolist()}")

    return cohort


if __name__ == "__main__":
    cohort = build_cohort()

    print("\n── Sample output ──")
    cols = ["icustay_id", "gender", "age_group", "ethnicity",
            "triage_score", "risk_band", "mortality", "icu_los_hours"]
    cols = [c for c in cols if c in cohort.columns]
    print(cohort[cols].head(10).to_string(index=False))

    print("\n── Score distribution ──")
    print(cohort["risk_band"].value_counts().to_string())

    print("\n── Demographic counts ──")
    for col in ["gender", "ethnicity", "age_group"]:
        if col in cohort.columns:
            print(f"\n{col}:")
            print(cohort[col].value_counts().to_string())
