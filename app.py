"""
app.py — AI Triage Bias Auditor
Safiya Khan | github.com/sofsof23
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent / "src"))

from scoring import VitalSigns, score_vitals
from audit import full_audit_report, summarise_bias_flags, SENSITIVE_ATTRS, REFERENCE_GROUPS

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Triage Bias Auditor",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Colour palette ────────────────────────────────────────────────────────────

TERRACOTTA = "#C84B31"
CREAM      = "#F0EDE8"
DARK       = "#0D0D0D"
MID        = "#1A1A1A"
MUTED      = "#666666"

RISK_COLOURS = {
    "Low":      "#2ECC71",
    "Moderate": "#F39C12",
    "High":     "#E74C3C",
    "Critical": "#8E44AD",
    "Unknown":  MUTED
}

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #0D0D0D;
    color: #F0EDE8;
}
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; }

.metric-card {
    background: #1A1A1A;
    border: 1px solid #2a2a2a;
    border-left: 3px solid #C84B31;
    border-radius: 4px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.5rem;
}
.metric-card .label { font-size: 0.75rem; color: #666; text-transform: uppercase; letter-spacing: 0.08em; }
.metric-card .value { font-size: 1.6rem; font-weight: 600; font-family: 'IBM Plex Mono', monospace; }

.bias-flag {
    background: rgba(200, 75, 49, 0.15);
    border: 1px solid #C84B31;
    border-radius: 4px;
    padding: 0.6rem 1rem;
    font-size: 0.85rem;
    margin: 0.3rem 0;
}
.bias-ok {
    background: rgba(46, 204, 113, 0.1);
    border: 1px solid #2ECC71;
    border-radius: 4px;
    padding: 0.6rem 1rem;
    font-size: 0.85rem;
    margin: 0.3rem 0;
}

.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: #C84B31;
    border-bottom: 1px solid #2a2a2a;
    padding-bottom: 0.4rem;
    margin: 1.5rem 0 1rem;
}
</style>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────

COHORT_PATH = Path(__file__).parent / "data" / "processed" / "cohort.csv"
DEMO_PATH   = Path(__file__).parent / "data" / "processed" / "demo_cohort.csv"


@st.cache_data
def load_cohort() -> pd.DataFrame:
    """Load cohort. Falls back to synthetic demo data if real data not found."""
    if COHORT_PATH.exists():
        return pd.read_csv(COHORT_PATH, low_memory=False)
    if DEMO_PATH.exists():
        return pd.read_csv(DEMO_PATH, low_memory=False)
    return _generate_demo()


def _generate_demo() -> pd.DataFrame:
    """Synthetic demo cohort, used when MIMIC-III Demo data has not been processed."""
    np.random.seed(42)
    n = 3000

    ethnicities = ["White", "Black / African American", "Hispanic / Latino", "Asian", "Other / Unknown"]
    eth_probs   = [0.55, 0.20, 0.12, 0.08, 0.05]

    age_groups  = ["18–44", "45–64", "65–74", "75+"]
    age_probs   = [0.20, 0.35, 0.25, 0.20]

    df = pd.DataFrame({
        "patientunitstayid": range(n),
        "gender":    np.random.choice(["Male", "Female"], n, p=[0.52, 0.48]),
        "ethnicity": np.random.choice(ethnicities, n, p=eth_probs),
        "age_group": np.random.choice(age_groups, n, p=age_probs),
        "hospitalid": np.random.randint(1, 50, n),
        "icu_los_hours": np.random.exponential(48, n).clip(1, 720),
    })

    # Inject realistic bias patterns (mirrors literature findings)
    base_score = np.random.beta(2, 4, n) * 100

    # Older patients scored higher on average
    age_adj = df["age_group"].map({"18–44": -5, "45–64": 0, "65–74": 5, "75+": 10}).fillna(0)

    # Documented under-triage in Black patients in US literature
    eth_adj = df["ethnicity"].map({
        "White": 0, "Black / African American": -4,
        "Hispanic / Latino": -2, "Asian": -1, "Other / Unknown": -1
    }).fillna(0)

    df["triage_score"] = (base_score + age_adj + eth_adj).clip(0, 100).round(1)
    df["risk_band"] = pd.cut(
        df["triage_score"],
        bins=[-1, 25, 50, 75, 101],
        labels=["Low", "Moderate", "High", "Critical"]
    )

    # Mortality correlated with score but with group-level noise
    mort_prob = (df["triage_score"] / 100) * 0.3 + eth_adj.abs() * 0.01
    df["mortality"] = np.random.binomial(1, mort_prob.clip(0, 1))

    return df


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚕️ Triage Bias Auditor")
    st.markdown(f"<span style='color:{MUTED}; font-size:0.8rem'>Safiya Khan · github.com/sofsof23</span>", unsafe_allow_html=True)
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["📊 Score Explorer", "⚖️ Bias Audit", "🧪 Patient Simulator"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("<div class='section-header'>Filters</div>", unsafe_allow_html=True)

    df_raw = load_cohort()

    gender_opts = ["All"] + sorted(df_raw["gender"].dropna().unique().tolist())
    sel_gender = st.selectbox("Gender", gender_opts)

    eth_opts = ["All"] + sorted(df_raw["ethnicity"].dropna().unique().tolist())
    sel_eth = st.selectbox("Ethnicity", eth_opts)

    age_opts = ["All"] + sorted(df_raw["age_group"].dropna().astype(str).unique().tolist())
    sel_age = st.selectbox("Age Group", age_opts)

    st.markdown("---")
    data_source = "⚠️ Demo data" if not COHORT_PATH.exists() else "✅ MIMIC-III Demo data"
    st.markdown(f"<span style='font-size:0.75rem; color:{MUTED}'>{data_source}</span>", unsafe_allow_html=True)
    if not COHORT_PATH.exists():
        st.caption("Run `python preprocess.py` after placing the MIMIC-III Demo CSVs in `data/raw/`.")


# ── Filter data ───────────────────────────────────────────────────────────────

df = df_raw.copy()
if sel_gender != "All":  df = df[df["gender"] == sel_gender]
if sel_eth    != "All":  df = df[df["ethnicity"] == sel_eth]
if sel_age    != "All":  df = df[df["age_group"].astype(str) == sel_age]

df = df.dropna(subset=["triage_score"])


# ── Page: Score Explorer ──────────────────────────────────────────────────────

if page == "📊 Score Explorer":
    st.markdown("# Score Explorer")
    st.markdown(f"<span style='color:{MUTED}'>Triage score distributions across demographic groups · n = {len(df):,}</span>", unsafe_allow_html=True)

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class='metric-card'>
            <div class='label'>Patients</div>
            <div class='value'>{len(df):,}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='metric-card'>
            <div class='label'>Mean Score</div>
            <div class='value'>{df['triage_score'].mean():.1f}</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        high_pct = (df["triage_score"] >= 50).mean() * 100
        st.markdown(f"""<div class='metric-card'>
            <div class='label'>High / Critical</div>
            <div class='value'>{high_pct:.1f}%</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        mort = df["mortality"].mean() * 100 if "mortality" in df.columns else 0
        st.markdown(f"""<div class='metric-card'>
            <div class='label'>Mortality Rate</div>
            <div class='value'>{mort:.1f}%</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-header'>Score Distribution by Group</div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        attr = st.selectbox("Group by", ["gender", "ethnicity", "age_group"], key="explorer_attr")
        fig = px.box(
            df, x=attr, y="triage_score", color=attr,
            color_discrete_sequence=px.colors.qualitative.Set2,
            labels={attr: attr.replace("_", " ").title(), "triage_score": "Triage Score"}
        )
        fig.update_layout(
            plot_bgcolor=MID, paper_bgcolor=DARK,
            font_color=CREAM, showlegend=False,
            xaxis=dict(gridcolor="#2a2a2a"), yaxis=dict(gridcolor="#2a2a2a")
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        mean_by_group = df.groupby(attr)["triage_score"].mean().reset_index()
        fig2 = px.bar(
            mean_by_group, x=attr, y="triage_score",
            color="triage_score",
            color_continuous_scale=[[0, "#2ECC71"], [0.5, "#F39C12"], [1, "#E74C3C"]],
            labels={attr: attr.replace("_", " ").title(), "triage_score": "Mean Score"}
        )
        fig2.update_layout(
            plot_bgcolor=MID, paper_bgcolor=DARK,
            font_color=CREAM, coloraxis_showscale=False,
            xaxis=dict(gridcolor="#2a2a2a"), yaxis=dict(gridcolor="#2a2a2a")
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("<div class='section-header'>Risk Band Breakdown</div>", unsafe_allow_html=True)
    band_counts = df.groupby([attr, "risk_band"]).size().reset_index(name="count")
    fig3 = px.bar(
        band_counts, x=attr, y="count", color="risk_band",
        color_discrete_map=RISK_COLOURS, barmode="stack",
        labels={attr: attr.replace("_", " ").title(), "count": "Patients", "risk_band": "Risk Band"}
    )
    fig3.update_layout(
        plot_bgcolor=MID, paper_bgcolor=DARK, font_color=CREAM,
        xaxis=dict(gridcolor="#2a2a2a"), yaxis=dict(gridcolor="#2a2a2a")
    )
    st.plotly_chart(fig3, use_container_width=True)


# ── Page: Bias Audit ──────────────────────────────────────────────────────────

elif page == "⚖️ Bias Audit":
    st.markdown("# Bias Audit")
    st.markdown(f"<span style='color:{MUTED}'>Fairness metrics across sensitive attributes · reference groups: Male, White, 45–64</span>", unsafe_allow_html=True)

    report = full_audit_report(df)
    flags  = summarise_bias_flags(report)

    if flags.empty:
        st.warning("Not enough data to compute bias metrics. Check your filters.")
        st.stop()

    # Summary flags
    st.markdown("<div class='section-header'>Bias Summary</div>", unsafe_allow_html=True)
    flagged = flags[flags["bias_flagged"]]
    if len(flagged) == 0:
        st.markdown("<div class='bias-ok'>✓ No groups flagged for significant score gap (threshold: 5 points)</div>", unsafe_allow_html=True)
    else:
        for _, row in flagged.iterrows():
            direction = "over-triaged" if row["score_gap"] > 0 else "under-triaged"
            st.markdown(f"""<div class='bias-flag'>
                ⚠️ <strong>{row['group']}</strong> ({row['attribute']}) — score gap of
                <strong>{row['score_gap']:+.1f} pts</strong> vs {row['reference_group']} ({direction})
            </div>""", unsafe_allow_html=True)

    # Per-attribute deep dive
    attr_sel = st.selectbox("Inspect attribute", [a for a in SENSITIVE_ATTRS if a in report])

    if attr_sel in report:
        m = report[attr_sel]

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("<div class='section-header'>Mean Score & Gap</div>", unsafe_allow_html=True)
            gap_df = m["score_gap"].sort_values("score_gap")
            fig = px.bar(
                gap_df, x="score_gap", y="group", orientation="h",
                color="score_gap",
                color_continuous_scale=[[0, "#2ECC71"], [0.5, CREAM], [1, TERRACOTTA]],
                labels={"score_gap": "Score Gap vs Reference", "group": ""},
                text="score_gap"
            )
            fig.update_traces(texttemplate="%{text:+.1f}", textposition="outside")
            fig.update_layout(
                plot_bgcolor=MID, paper_bgcolor=DARK, font_color=CREAM,
                coloraxis_showscale=False,
                xaxis=dict(gridcolor="#2a2a2a", zeroline=True, zerolinecolor=MUTED),
                yaxis=dict(gridcolor="#2a2a2a")
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("<div class='section-header'>High-Acuity Flag Rate</div>", unsafe_allow_html=True)
            parity_df = m["parity_gap"]
            fig2 = px.bar(
                parity_df, x="group", y="flag_rate",
                color="parity_gap",
                color_continuous_scale=[[0, "#2ECC71"], [0.5, CREAM], [1, TERRACOTTA]],
                labels={"flag_rate": "Flag Rate", "group": ""},
                text=parity_df["flag_rate"].apply(lambda x: f"{x:.1%}")
            )
            fig2.update_traces(textposition="outside")
            fig2.update_layout(
                plot_bgcolor=MID, paper_bgcolor=DARK, font_color=CREAM,
                coloraxis_showscale=False,
                xaxis=dict(gridcolor="#2a2a2a"), yaxis=dict(gridcolor="#2a2a2a", tickformat=".0%")
            )
            st.plotly_chart(fig2, use_container_width=True)

        if "mortality" in df.columns:
            st.markdown("<div class='section-header'>Calibration — Mortality Rate by Score Band</div>", unsafe_allow_html=True)
            cal_df = m["calibration"]
            if not cal_df.empty:
                fig3 = px.bar(
                    cal_df, x="score_band", y="mortality_rate", color="group",
                    barmode="group", text=cal_df["mortality_rate"].apply(lambda x: f"{x:.1%}"),
                    labels={"mortality_rate": "Mortality Rate", "score_band": "Score Band", "group": "Group"}
                )
                fig3.update_traces(textposition="outside")
                fig3.update_layout(
                    plot_bgcolor=MID, paper_bgcolor=DARK, font_color=CREAM,
                    xaxis=dict(gridcolor="#2a2a2a"), yaxis=dict(gridcolor="#2a2a2a", tickformat=".0%")
                )
                st.plotly_chart(fig3, use_container_width=True)

        st.markdown("<div class='section-header'>Full Metrics Table</div>", unsafe_allow_html=True)
        st.dataframe(
            m["distribution"].style.background_gradient(subset=["mean_score"], cmap="RdYlGn"),
            use_container_width=True
        )


# ── Page: Patient Simulator ───────────────────────────────────────────────────

elif page == "🧪 Patient Simulator":
    st.markdown("# Patient Simulator")
    st.markdown(f"<span style='color:{MUTED}'>Enter patient vitals to compute a triage score and see equity flags</span>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("<div class='section-header'>Vital Signs</div>", unsafe_allow_html=True)
        hr   = st.slider("Heart Rate (bpm)",        20,  300, 75)
        rr   = st.slider("Respiratory Rate (/min)", 4,   60,  16)
        spo2 = st.slider("SpO₂ (%)",                50,  100, 98)
        temp = st.slider("Temperature (°C)",        25.0, 45.0, 37.0, step=0.1)
        sbp  = st.slider("Systolic BP (mmHg)",      40,  300, 120)

        st.markdown("<div class='section-header'>Demographics</div>", unsafe_allow_html=True)
        sim_gender = st.selectbox("Gender", ["Male", "Female", "Unknown"])
        sim_eth    = st.selectbox("Ethnicity", ["White", "Black / African American", "Hispanic / Latino", "Asian", "Other / Unknown"])
        sim_age    = st.selectbox("Age Group", ["18–44", "45–64", "65–74", "75+"])

    with col2:
        vitals = VitalSigns(hr=hr, rr=rr, spo2=spo2, temp=temp, sbp=sbp)
        result = score_vitals(vitals)
        score  = result["score"]
        band   = result["risk_band"]
        colour = RISK_COLOURS.get(band, MUTED)

        st.markdown("<div class='section-header'>Triage Score</div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style='text-align:center; padding: 2rem; background:{MID}; border-radius:8px; border: 2px solid {colour}'>
            <div style='font-size:4rem; font-weight:700; font-family:IBM Plex Mono; color:{colour}'>{score}</div>
            <div style='font-size:1.2rem; color:{colour}; text-transform:uppercase; letter-spacing:0.1em'>{band}</div>
            <div style='font-size:0.8rem; color:{MUTED}; margin-top:0.5rem'>Completeness: {result['completeness']}%</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div class='section-header'>Vital Breakdown</div>", unsafe_allow_html=True)
        for vital, info in result["breakdown"].items():
            flag_icon = "⚠️" if info["flagged"] else "✓"
            flag_col  = TERRACOTTA if info["flagged"] else "#2ECC71"
            st.markdown(f"""
            <div style='display:flex; justify-content:space-between; padding:0.4rem 0; border-bottom:1px solid #2a2a2a; font-size:0.85rem'>
                <span>{flag_icon} <strong>{vital.upper()}</strong> — {info['value']}</span>
                <span style='color:{flag_col}'>Normal: {info['normal_range']}</span>
            </div>
            """, unsafe_allow_html=True)

        # Equity context
        st.markdown("<div class='section-header'>Equity Context</div>", unsafe_allow_html=True)
        group_df = df_raw[
            (df_raw["gender"] == sim_gender) &
            (df_raw["ethnicity"] == sim_eth) &
            (df_raw["age_group"].astype(str) == sim_age)
        ]["triage_score"]

        if len(group_df) > 0:
            group_mean = group_df.mean()
            overall_mean = df_raw["triage_score"].mean()
            gap = group_mean - overall_mean
            direction = "above" if gap > 0 else "below"
            st.markdown(f"""
            <div class='{"bias-flag" if abs(gap) > 5 else "bias-ok"}'>
                Patients matching this profile score on average <strong>{group_mean:.1f}</strong>
                ({abs(gap):.1f} pts {direction} overall mean of {overall_mean:.1f})
            </div>
            """, unsafe_allow_html=True)
        else:
            st.caption("Not enough matching patients in dataset for equity context.")
