# AI Triage Bias Auditor

> *Does a triage score treat patients fairly across age, sex and ethnicity?*

An interactive fairness audit of a transparent, rule-based ICU triage score. It measures whether the score differs across demographic groups, and whether those differences are matched by differences in outcome.

[Portfolio](https://safiyakhan.netlify.app) · [LinkedIn](https://www.linkedin.com/in/safiya-salman-khan-573153325)

---

## Research question

Triage scores are increasingly used to prioritise patients in busy or resource-constrained hospitals. If a score behaves differently across demographic groups without a clinical reason, it can quietly shift who gets attention first. This project asks:

**Does this triage score differ by age, sex or ethnicity, and do those differences track real differences in risk?**

---

## Dashboard pages

| Page | What it shows |
|---|---|
| **Score Explorer** | Score distributions by demographic group: box plots, bar charts, risk-band breakdown |
| **Bias Audit** | Fairness metrics: score gap, demographic parity, mortality calibration by group |
| **Patient Simulator** | Enter vitals to get a score, with context from the matched demographic group |

---

## Fairness metrics

All metrics are computed in `audit.py` with pandas.

- **Score gap**: mean triage score difference between each group and a reference group (Male / White / 45–64)
- **Demographic parity**: difference in the high-acuity flag rate across groups
- **Calibration**: within each risk band, whether in-hospital mortality is similar across groups

Groups with a score gap above 5 points are flagged for review.

---

## Data

The audit runs on the **MIMIC-III Clinical Database Demo** (PhysioNet): 136 ICU stays from 100 patients. The demo is openly available and does not require credentialed access.

> Johnson AEW, Pollard TJ, Mark RG. MIMIC-III Clinical Database Demo (version 1.4). *PhysioNet* 2019. doi: [10.13026/C2HM2Q](https://doi.org/10.13026/C2HM2Q)

**Required tables** (place the CSVs in `data/raw/`): `PATIENTS.csv`, `ADMISSIONS.csv`, `ICUSTAYS.csv`, `CHARTEVENTS.csv`

Without these files, the app runs on a synthetic demo cohort so the dashboard can be explored.

**Limitation:** with 136 stays, subgroups are small and the metrics are descriptive, not statistically conclusive. The pipeline is written so it can be re-run on the full MIMIC-III database with credentialed access.

---

## Run locally

```bash
git clone https://github.com/safiyakhan46/ai-triage-bias-auditor.git
cd ai-triage-bias-auditor

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Synthetic demo data
streamlit run app.py

# MIMIC-III Demo data: place the CSVs in data/raw/, then
python preprocess.py
streamlit run app.py
```

---

## Project structure

```
ai-triage-bias-auditor/
├── app.py                  # Streamlit app (3 pages)
├── preprocess.py           # MIMIC-III → data/processed/cohort.csv
├── scoring.py              # Triage score (0–100)
├── audit.py                # Fairness metrics
├── 01_eda.ipynb            # Exploratory analysis
├── 02_triage_scoring.ipynb # Score checks
├── 03_bias_audit.ipynb     # Fairness audit
├── requirements.txt
└── data/                   # raw/ and processed/ (gitignored)
```

---

## Triage score

A transparent weighted score, so every number can be traced back to the vitals:

| Component | Weight | Vitals used |
|---|---|---|
| Deviation from clinical normal ranges | 40% | HR, RR, SpO₂, Temp, SBP |
| Instability (standard deviation) | 30% | All of the above |
| Data completeness | 30% | Penalty for missing vitals |

Score 0–100 · Low (≤25) · Moderate (≤50) · High (≤75) · Critical (>75)

This is a research prototype for studying fairness measurement, not a validated clinical tool.

---

## Tech stack

Python · pandas · NumPy · Plotly · Streamlit

---

## Related work

- [Hospital Readmission Risk Prediction](https://github.com/safiyakhan46/healthcare-readmission-ai)
- [Does Retrieval Help? RAG evaluation on NIH health guidance](https://github.com/safiyakhan46/RAG_Healthcare_Guidance_Experiment)
- [Auditing Algorithmic Bias in AI-Assisted ICU Triage Systems: A Fairness Audit Framework Using the MIMIC-III Clinical Database](https://zenodo.org/records/20451749) (Zenodo, 2026)

---

## Author

**Safiya Salman Khan**, Computer Science (AI), Eucléa Business School Middle East · CAPM®

[Portfolio](https://safiyakhan.netlify.app) · [GitHub](https://github.com/safiyakhan46) · [LinkedIn](https://www.linkedin.com/in/safiya-salman-khan-573153325) · [ORCID](https://orcid.org/0009-0008-9454-8400)

---

## License

MIT for the code. MIMIC-III Demo data is subject to its PhysioNet license.
