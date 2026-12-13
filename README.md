# Credit Risk Underwriting, Probability Calibration & ECOA Explainability

An end-to-end, leakage-free **Credit Risk Default Probability (PD), Expected Profit Optimization, and ECOA Explainability** system built on **LendingClub 2007–2014** loan origination data. Designed for **local CPU** and **Google Colab GPU** execution.

---

## Why This Architecture? (5 Core Fixes Over Standard Capstone Notebooks)

1. **Zero Data Leakage (`src/credit_risk/data.py`, `src/credit_risk/features.py`):**
   - Strict origination-time feature whitelist (`ORIGINATION_FEATURES`) with automated `audit_no_leakage()` checks blocking post-origination servicing columns (`funded_amnt`, `out_prncp`, `total_rec_prncp`, `recoveries`, etc.) and LendingClub internal `grade`/`sub_grade`.
   - All imputation, `QuantileWinsorizer`, `RareCategoryGrouper`, and encoding run inside `sklearn.pipeline.Pipeline` during expanding-window `TimeSeriesSplit` cross-validation.
2. **Chronological Out-of-Time (OOT) Validation & Right-Censoring Fix:**
   - Drops immature active loans (`Current`, `In Grace Period`) to eliminate right-censoring bias.
   - Splits data chronologically by `issue_d` snapped to whole-month boundaries (`70% Train / 15% Val / 15% OOT Test`, zero overlapping months).
   - Fixes 2-digit year wraparound in `earliest_cr_line` (e.g., `Nov-68` -> `1968`, not `2068`).
3. **True Calibrated Probability of Default — No SMOTE Distortion (`src/credit_risk/calibration.py`):**
   - Preserves real default base rates rather than distorting probabilities with SMOTE/SMOTETomek.
   - Compares uncalibrated, Sigmoid (Platt), and Isotonic calibration on Validation via 3-fold out-of-sample Log-Loss / Brier Score / ECE, then fits the winning calibrator on Validation.
4. **Business Profit Objective vs. Arbitrary Classification Cutoffs (`src/credit_risk/business_metrics.py`):**
   - Computes empirical Loss Given Default (LGD) strictly on training defaults.
   - Optimizes the PD approval cutoff $\tau^*$ on Validation realized profit ($\text{Net Interest} - \text{Amortizing Cost of Funds} - \text{LGD}\times\text{Principal}$) and benchmarks on the untouched OOT Test set against `Approve All`, `PD <= 0.50`, `Loan-Level Expected Profit > 0`, and an `LC Grade-Only` baseline.
5. **ECOA Adverse Action Explainability & Drift Monitoring (`src/credit_risk/explainability.py`, `src/credit_risk/monitoring.py`):**
   - Keeps raw delinquency & derogatory counts (`delinq_2yrs`, `pub_rec`) alongside interaction terms.
   - Maps `TreeExplainer` SHAP drivers into standardized **ECOA Adverse Action Reason Codes** (`AA01`–`AA20`) plus actionable **counterfactual recourse**.
   - Tracks Train-to-OOT **Population Stability Index (PSI)** across PD scores and origination features.

---

## Project Structure

```text
├── configs/config.yaml                # Dataset, split, business cost, device & SHAP config
├── src/credit_risk/
│   ├── config.py                      # Config loader & local CPU / Colab CUDA GPU detection
│   ├── data.py                        # Streaming ingestion, leakage audit, OOT split, LGD
│   ├── features.py                    # IterativeImputer (MAR), delinq recency, winsorizer, Yeo-Johnson
│   ├── models.py                      # LR, HistGB, LightGBM, XGBoost + TimeSeriesSplit CV
│   ├── calibration.py                 # Platt/Isotonic calibration + Brier/ECE/Log-Loss
│   ├── business_metrics.py            # ROC/Gini/KS/PR-AUC + Expected Profit & cutoff optimizer
│   ├── explainability.py              # SHAP TreeExplainer + ECOA reason codes + recourse
│   ├── monitoring.py                  # Population Stability Index (PSI) drift checks
│   ├── train.py                       # CLI training, calibration, evaluation & plotting pipeline
│   ├── predict.py                     # UnderwritingDecisionEngine (single, batch, what-if, memo)
│   └── api.py                         # FastAPI REST backend (/underwrite, /what-if, /underwrite/batch)
├── app/
│   └── streamlit_app.py               # Interactive Credit Risk Underwriting & Explainability Copilot UI
├── notebooks/
│   ├── 01_credit_risk_modeling_and_evaluation.ipynb
│   └── 02_eda_skewness_and_feature_engineering.ipynb
├── tests/
│   ├── test_pipeline.py               # Pytest suite for leakage, splits, calibration, PSI
│   └── test_copilot_api.py            # FastAPI endpoint & Streamlit headless UI tests
├── artifacts/                         # Saved model bundle, metrics.json, psi_report.json, plots/
└── legacy_hmeq/                       # Archived original HMEQ capstone notebook & CSV
```

---

## Quickstart (Local & Google Colab)

### Local Setup
```bash
python -m venv .venv
# Windows: .\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Linux/Mac: source .venv/bin/activate && pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation --no-deps

# Run tests
.\.venv\Scripts\python.exe -m pytest -v

# Download LendingClub dataset, train, calibrate & evaluate OOT
.\.venv\Scripts\python.exe -m credit_risk.train

# Launch Credit Risk Underwriting & Explainability Copilot UI (Streamlit)
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py

# Launch FastAPI REST API (Swagger docs at http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m uvicorn credit_risk.api:app --reload
```

### Google Colab (GPU)
1. Upload/clone the repository into Colab and enable **Runtime -> Change runtime type -> T4 GPU**.
2. Install requirements (`pip install -r requirements.txt && pip install -e . --no-deps`).
3. Run `python -m credit_risk.train` or open `notebooks/01_credit_risk_modeling_and_evaluation.ipynb` — `detect_device("auto")` automatically switches XGBoost to `device="cuda"`.

---

## Verified Out-of-Time (OOT) Results

**Dataset & Chronological Split (LendingClub 2007–2014, 237,695 matured loans):**
- **Train (`2007-06` to `2014-01`):** 170,359 loans | Default Rate: `19.45%` | Empirical Train LGD: `61.30%`
- **Validation (`2014-02` to `2014-06`):** 32,348 loans | Default Rate: `25.81%` *(calibration + threshold tuning)*
- **OOT Test (`2014-07` to `2014-12`):** 34,988 loans | Default Rate: `27.12%` *(untouched final holdout)*

### OOT Test Model Leaderboard (59 Clean Processed Features, Without `grade` / `sub_grade`)

| Model | ROC-AUC | Gini | KS | PR-AUC | Brier Score | Log-Loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lightgbm` (tuned) | **0.7182** | **0.4364** | **0.3181** | 0.4703 | 0.1772 | 0.5308 | 0.0473 |
| `ensemble_gbdt_lr` (soft voting) | 0.7179 | 0.4358 | 0.3169 | **0.4704** | 0.1773 | 0.5310 | 0.0477 |
| **xgboost_calibrated (sigmoid, tuned)** *(Champion)* | 0.7170 | 0.4340 | 0.3169 | 0.4693 | **0.1763** | **0.5291** | **0.0223** |
| xgboost (tuned, uncalibrated) | 0.7170 | 0.4340 | 0.3169 | 0.4693 | 0.1774 | 0.5314 | 0.0475 |
| hist_gradient_boosting | 0.7152 | 0.4304 | 0.3121 | 0.4655 | 0.1781 | 0.5332 | 0.0495 |
| logistic_regression (Yeo-Johnson) | 0.7120 | 0.4240 | 0.3087 | 0.4625 | 0.1784 | 0.5342 | 0.0467 |
| lc_grade_baseline (`grade` only) | 0.6772 | 0.3544 | 0.2530 | 0.3943 | 0.1855 | 0.5513 | 0.0495 |

### OOT Test Business Policy Comparison ($496.5M Applicant Pool)

| Policy | Approved Loans | Approval Rate | Approved Default Rate | Total Profit ($) | ROI (%) | Profit Lift vs. Approve All |
|---|---:|---:|---:|---:|---:|---:|
| **Loan-Level Positive Expected Profit (`EP > 0`)** | 19,024 | 54.37% | 21.82% | **+$11,115,075** | **+4.06%** | **+$15,811,450** |
| Optimal Portfolio Cutoff (`PD <= 0.375`) | 28,073 | 80.24% | 21.44% | +$5,034,946 | +1.33% | +$9,731,321 |
| Naive ML Cutoff (`PD <= 0.500`) | 31,714 | 90.64% | 24.07% | +$2,753,974 | +0.63% | +$7,450,349 |
| LC Grade-Only Baseline (`PD <= 0.430`) | 34,988 | 100.00% | 27.12% | -$4,696,375 | -0.95% | $0 |
| Approve All (No Model) | 34,988 | 100.00% | 27.12% | -$4,696,375 | -0.95% | $0 |

### Key Takeaways & Monitoring
- **EDA-Driven Missingness, Winsorization & Pruning ([02_eda_skewness_and_feature_engineering.ipynb](notebooks/02_eda_skewness_and_feature_engineering.ipynb)):** Dropped `>85%` redundant/time-confounded bureau lookbacks (`mths_since_last_record`, `mths_since_last_major_derog`), fixed 820 impossible 2007–2009 `0.0`s on `mths_since_last_delinq` into `delinq_recency_risk` + flag, applied leakage-free `IterativeImputer` (`Ridge` + `is_mortgage`) on predictable MAR bureau balances (`tot_cur_bal` & `total_rev_hi_lim`), kept `emp_length_missing`, restricted Yeo-Johnson to the 5 truly continuous right-skewed raw features, and pruned 6 zero-SHAP numeric features (`65 -> 59` processed features), lifting `logistic_regression` CV ROC-AUC (`0.6920 -> 0.6955`).
- **Calibration Impact:** Under a rising default regime (`19.45%` Train -> `27.12%` OOT Test), Platt (Sigmoid) calibration cut Expected Calibration Error (ECE) by **53%** (`0.0475 -> 0.0223`).
- **Drift Monitoring (PSI):** **All 19 monitored variables (`18` active raw features + `predicted_pd = 0.0507`) are `Stable` (`max PSI = 0.0702 < 0.10`).**
