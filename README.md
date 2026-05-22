# AI Triage Bias Auditor ⚕️⚖️

> *Does AI triage score fairly across demographic groups in clinical settings?*

An interactive fairness audit tool that detects and visualises demographic disparities in AI-generated triage scores, built on the eICU Collaborative Research Database.

🔗 **[Live Dashboard](#)** · [Portfolio](https://safiyakhan.netlify.app) · [LinkedIn](https://www.linkedin.com/in/safiya-salman-khan-573153325)

---

## Research question

AI triage algorithms are increasingly deployed in resource-constrained hospitals. If training data reflects historical inequities, the algorithm will reproduce them. This project asks:

**Do AI triage scoring systems disadvantage patients by age, sex, or ethnicity — and by how much?**

---

## Dashboard pages

| Page | What it shows |
|---|---|
| **Score Explorer** | Score distributions by demographic group — box plots, bar charts, risk band breakdown |
| **Bias Audit** | Fairness metrics: score gap, demographic parity, mortality calibration by group |
| **Patient Simulator** | Enter vitals → get a score + equity context vs matched demographic group |

---

## Fairness metrics

- **Score gap** — mean triage score difference between each group and the reference group (Male / White / 45–64)
- **Demographic parity** — difference in high-acuity flag rate across groups
- **Calibration** — within each risk band, is mortality rate equal across demographic groups?

Groups with a score gap > 5 points are flagged as potentially biased.

---

## Data

This project uses the **eICU Collaborative Research Database v2.0** (PhysioNet).

> Pollard TJ, Johnson AEW, Raffa JD, Celi LA, Mark RG, Badawi O. The eICU Collaborative Research Database, a freely available multi-center database for critical care research. *Scientific Data* 2018; 5:180178. doi: [10.1038/sdata.2018.178](https://doi.org/10.1038/sdata.2018.178)

**Access:** Apply at [physionet.org/content/eicu-crd/2.0/](https://physionet.org/content/eicu-crd/2.0/) — free with credentialing (usually approved within 24–48h).

**Required tables** (place CSVs in `data/raw/`):
- `patient.csv`
- `vitalPeriodic.csv`
- `apachePatientResult.csv`

---

## Run locally

```bash
git clone https://github.com/sofsof23/ai-triage-bias-auditor.git
cd ai-triage-bias-auditor

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Without eICU data — runs on synthetic demo data
streamlit run app.py

# With eICU data
# Place CSVs in data/raw/, then:
python src/preprocess.py
streamlit run app.py
```

---

## Project structure

```
ai-triage-bias-auditor/
├── app.py                      # Streamlit entry point (3 pages)
├── requirements.txt
├── src/
│   ├── preprocess.py           # eICU → cohort.csv pipeline
│   ├── scoring.py              # Triage scoring algorithm (0-100)
│   └── audit.py                # Fairness metric calculations
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory data analysis
│   ├── 02_triage_scoring.ipynb # Score validation
│   └── 03_bias_audit.ipynb     # Full fairness audit
├── data/
│   ├── raw/                    # Place eICU CSVs here (gitignored)
│   └── processed/              # cohort.csv output (gitignored)
├── .streamlit/config.toml
└── README.md
```

---

## Triage scoring algorithm

Adapted from the HMG CareCommand ICU dashboard. Weighted combination of:

| Component | Weight | Vitals used |
|---|---|---|
| Vital deviation from clinical normals | 40% | HR, RR, SpO₂, Temp, SBP |
| Vital instability (std dev) | 30% | All above |
| Data completeness | 30% | Missing vital penalty |

Score 0–100 · Low (≤25) · Moderate (≤50) · High (≤75) · Critical (>75)

---

## Tech stack

Python · pandas · NumPy · Fairlearn · scikit-learn · Plotly · Streamlit · Streamlit Community Cloud

---

## Related work

- [Global Clinician Workforce Dashboard](https://github.com/sofsof23/healthcare-workforce-dashboard) — WHO GHO data, macro workforce equity context
- [HMG CareCommand](https://github.com/sofsof23) — ICU triage dashboard for Sulaiman Al Habib Medical Group
- [Blockchain & Patient Privacy](https://zenodo.org/record/) — Published research on privacy preservation in telemedicine

---

## Author

**Safiya Khan** — CS (AI), Euclea University · CAPM® · Lean Six Sigma Black Belt

[Portfolio](https://safiyakhan.netlify.app) · [GitHub](https://github.com/sofsof23) · [LinkedIn](https://www.linkedin.com/in/safiya-salman-khan-573153325) · [ORCID](https://orcid.org/0009-0008-9454-8400)

---

## License

MIT — data subject to PhysioNet Credentialed Health Data License 1.5.0
