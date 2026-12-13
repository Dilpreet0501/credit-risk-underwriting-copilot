"""Unit and integration tests for leakage-free credit risk underwriting system."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from credit_risk.business_metrics import (
    compute_loan_cashflows,
    evaluate_business_policies,
    optimize_pd_threshold,
)
from credit_risk.calibration import fit_and_select_calibrator
from credit_risk.data import (
    ORIGINATION_FEATURES,
    POST_ORIGINATION_LEAKAGE_COLS,
    audit_no_leakage,
    chronological_oot_split,
    compute_empirical_lgd,
    prepare_matured_dataframe,
    split_features_target_meta,
)
from credit_risk.features import (
    ALL_MODEL_NUMERIC_FEATURES,
    CreditFeatureEngineer,
    NO_WINSOR_NO_TRANSFORM_NUMERIC_FEATURES,
    QuantileWinsorizer,
    RareCategoryGrouper,
    SKEWED_CONTINUOUS_FEATURES,
    SkewnessTransformer,
    WINSORIZE_ONLY_FEATURES,
    build_preprocessor,
)
from credit_risk.models import build_model_pipelines, build_smote_model_pipelines, build_voting_ensemble
from credit_risk.monitoring import compute_psi
from credit_risk.predict import UnderwritingDecisionEngine


def _make_synthetic_raw_lc(n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    months = ["Jan-11", "Feb-11", "Mar-11", "Apr-11", "May-11", "Jun-11", "Jul-11", "Aug-11", "Sep-11"]
    statuses = ["Fully Paid", "Charged Off", "Current"]
    probs = [0.65, 0.25, 0.10]

    loan_amnt = rng.integers(3000, 30000, size=n).astype(float)
    int_rate = rng.uniform(6.0, 24.0, size=n)
    term_num = rng.choice([36, 60], size=n)
    installment = (loan_amnt * (1 + (int_rate / 100.0) * (term_num / 12.0))) / term_num

    status_col = rng.choice(statuses, size=n, p=probs)
    funded_amnt = loan_amnt.copy()
    total_rec_prncp = np.where(status_col == "Fully Paid", funded_amnt, funded_amnt * 0.35)
    recoveries = np.where(status_col == "Charged Off", funded_amnt * 0.05, 0.0)

    return pd.DataFrame(
        {
            "loan_amnt": loan_amnt,
            "funded_amnt": funded_amnt,
            "term": [f" {t} months" for t in term_num],
            "int_rate": int_rate,
            "installment": installment,
            "grade": rng.choice(["A", "B", "C", "D"], size=n),
            "sub_grade": rng.choice(["A1", "B2", "C3", "D4"], size=n),
            "emp_length": rng.choice(["< 1 year", "3 years", "10+ years", None], size=n),
            "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], size=n),
            "annual_inc": rng.uniform(30000, 150000, size=n),
            "verification_status": rng.choice(["Verified", "Not Verified"], size=n),
            "issue_d": rng.choice(months, size=n),
            "loan_status": status_col,
            "purpose": rng.choice(["debt_consolidation", "credit_card", "small_business"], size=n),
            "addr_state": rng.choice(["CA", "NY", "TX", "WY"], size=n),
            "dti": rng.uniform(2.0, 38.0, size=n),
            "delinq_2yrs": rng.choice([0.0, 1.0, 2.0], size=n, p=[0.7, 0.2, 0.1]),
            "earliest_cr_line": rng.choice(["Jan-98", "Nov-68", "May-04"], size=n),
            "inq_last_6mths": rng.integers(0, 5, size=n).astype(float),
            "mths_since_last_delinq": rng.choice([np.nan, 12.0, 36.0], size=n),
            "mths_since_last_record": rng.choice([np.nan, 48.0], size=n),
            "open_acc": rng.integers(3, 18, size=n).astype(float),
            "pub_rec": rng.choice([0.0, 1.0], size=n, p=[0.85, 0.15]),
            "revol_bal": rng.uniform(500, 35000, size=n),
            "revol_util": rng.uniform(5.0, 95.0, size=n),
            "total_acc": rng.integers(5, 35, size=n).astype(float),
            "initial_list_status": rng.choice(["f", "w"], size=n),
            "total_rec_prncp": total_rec_prncp,
            "recoveries": recoveries,
            "collections_12_mths_ex_med": rng.choice([0.0, 1.0], size=n, p=[0.95, 0.05]),
            "mths_since_last_major_derog": rng.choice([np.nan, 24.0], size=n),
            "acc_now_delinq": np.zeros(n),
            "tot_coll_amt": rng.choice([0.0, 500.0, np.nan], size=n),
            "tot_cur_bal": rng.uniform(1000, 100000, size=n),
            "total_rev_hi_lim": rng.uniform(5000, 60000, size=n),
        }
    )


def test_leakage_audit_rejects_post_origination_columns():
    audit_no_leakage(ORIGINATION_FEATURES)
    for col in ["funded_amnt", "total_rec_prncp", "recoveries", "out_prncp", "grade", "issue_d"]:
        with pytest.raises(ValueError):
            audit_no_leakage(ORIGINATION_FEATURES + [col])
    assert set(ORIGINATION_FEATURES).isdisjoint(POST_ORIGINATION_LEAKAGE_COLS)


def test_matured_prep_and_chronological_oot_split():
    raw = _make_synthetic_raw_lc(240)
    matured = prepare_matured_dataframe(
        raw,
        good_statuses=["Fully Paid"],
        bad_statuses=["Charged Off"],
    )
    assert "Current" not in matured["loan_status"].values
    assert (matured["credit_history_months"] >= 0).all()
    assert matured["credit_history_months"].max() < 1200  # century wraparound fixed (Nov-68 -> 1968, not 2068)

    tr, va, te = chronological_oot_split(matured, train_frac=0.60, val_frac=0.20)
    assert tr["issue_d"].max() < va["issue_d"].min()
    assert va["issue_d"].max() < te["issue_d"].min()

    X_tr, y_tr, meta_tr = split_features_target_meta(tr)
    assert list(X_tr.columns) == ORIGINATION_FEATURES
    lgd = compute_empirical_lgd(meta_tr, y_tr)
    assert 0.0 <= lgd <= 1.0


def test_feature_engineering_preserves_raw_risk_features_and_no_leakage():
    raw = _make_synthetic_raw_lc(120)
    matured = prepare_matured_dataframe(raw, ["Fully Paid"], ["Charged Off"])
    X, _, _ = split_features_target_meta(matured)

    fe = CreditFeatureEngineer()
    X_eng = fe.fit_transform(X)
    assert "delinq_2yrs" in X_eng.columns
    assert "pub_rec" in X_eng.columns
    assert "post_loan_dti" in X_eng.columns
    assert "delinq_recency_risk" in X_eng.columns
    assert "mths_since_last_delinq_missing" in X_eng.columns
    assert "emp_length_missing" in X_eng.columns
    assert "tot_cur_bal_missing" in X_eng.columns
    for dropped in (
        "mths_since_last_record",
        "mths_since_last_major_derog",
        "mths_since_last_delinq",
        "collections_12_mths_ex_med",
        "acc_now_delinq",
        "high_dti_flag",
        "any_delinq_flag",
        "any_pubrec_flag",
        "derog_delinq_interaction",
    ):
        assert dropped not in X_eng.columns
    assert not (X_eng["delinq_2yrs"].fillna(0) == 0).all()
    assert int(X_eng[ALL_MODEL_NUMERIC_FEATURES].isna().sum().sum()) == 0

    # Verify 2007-2009 zero-placeholder fix (delinq_2yrs==0 & mths_since_last_delinq==0.0 -> missing flag + 0 risk)
    # and MAR IterativeImputer + tot_coll_amt median=0.0
    X_edge = X.copy()
    X_edge.iloc[0, X_edge.columns.get_loc("delinq_2yrs")] = 0.0
    X_edge.iloc[0, X_edge.columns.get_loc("mths_since_last_delinq")] = 0.0
    X_edge.iloc[0, X_edge.columns.get_loc("tot_cur_bal")] = np.nan
    X_edge.iloc[0, X_edge.columns.get_loc("total_rev_hi_lim")] = np.nan
    X_edge.iloc[0, X_edge.columns.get_loc("tot_coll_amt")] = np.nan
    X_edge_eng = fe.transform(X_edge)
    assert X_edge_eng["mths_since_last_delinq_missing"].iloc[0] == 1.0
    assert X_edge_eng["delinq_recency_risk"].iloc[0] == 0.0
    assert X_edge_eng["tot_cur_bal_missing"].iloc[0] == 1.0
    assert np.isfinite(X_edge_eng["tot_cur_bal"].iloc[0])
    assert np.isfinite(X_edge_eng["total_rev_hi_lim"].iloc[0])
    assert X_edge_eng["tot_coll_amt"].iloc[0] == pytest.approx(fe.raw_medians_["tot_coll_amt"])

    # Verify early CV folds where MAR columns are 100% NaN do not raise/shift columns
    X_all_nan_mar = X.copy()
    X_all_nan_mar["tot_cur_bal"] = np.nan
    X_all_nan_mar["total_rev_hi_lim"] = np.nan
    fe_early = CreditFeatureEngineer()
    X_early_eng = fe_early.fit_transform(X_all_nan_mar)
    assert fe_early.active_mar_cols_ == []
    assert (X_early_eng["tot_cur_bal"] == 0.0).all()
    assert (X_early_eng["total_rev_hi_lim"] == 0.0).all()

    # Verify discrete inq_last_6mths & zero-inflated tot_coll_amt are Winsorize-Only (not Yeo-Johnson)
    assert "inq_last_6mths" in WINSORIZE_ONLY_FEATURES
    assert "tot_coll_amt" in WINSORIZE_ONLY_FEATURES
    assert "inq_last_6mths" not in SKEWED_CONTINUOUS_FEATURES
    assert "tot_coll_amt" not in SKEWED_CONTINUOUS_FEATURES

    # Verify numeric column partitioning is exact (no missing or duplicate features)
    all_grouped = SKEWED_CONTINUOUS_FEATURES + WINSORIZE_ONLY_FEATURES + NO_WINSOR_NO_TRANSFORM_NUMERIC_FEATURES
    assert len(all_grouped) == len(ALL_MODEL_NUMERIC_FEATURES)
    assert set(all_grouped) == set(ALL_MODEL_NUMERIC_FEATURES)

    # Verify sparse counts AND symmetric columns (-0.5 <= skew <= 0.5) are NOT clipped/transformed
    X_sparse = X.copy()
    X_sparse.iloc[0, X_sparse.columns.get_loc("delinq_2yrs")] = 5.0
    X_sparse.iloc[0, X_sparse.columns.get_loc("pub_rec")] = 3.0
    X_sparse.iloc[0, X_sparse.columns.get_loc("dti")] = 99.5
    X_sparse.iloc[0, X_sparse.columns.get_loc("int_rate")] = 28.5
    y_dummy = matured["default"]
    prep = build_preprocessor(scale_numeric=False, transform_skewed=True)
    X_eng_sparse = fe.fit_transform(X_sparse)
    X_proc = prep.fit_transform(X_eng_sparse, y_dummy)
    feat_names = list(prep.get_feature_names_out())
    assert "delinq_2yrs" in feat_names
    assert "pub_rec" in feat_names
    assert X_proc[0, feat_names.index("delinq_2yrs")] == 5.0
    assert X_proc[0, feat_names.index("pub_rec")] == 3.0
    assert X_proc[0, feat_names.index("dti")] == pytest.approx(99.5)
    assert X_proc[0, feat_names.index("int_rate")] == pytest.approx(28.5)

    # Verify SkewnessTransformer reduces heavy right skew on training fold
    skew_arr = np.exp(np.linspace(0.0, 4.0, 200)).reshape(-1, 1)
    st = SkewnessTransformer().fit(skew_arr)
    skew_out = st.transform(skew_arr).ravel()
    assert abs(pd.Series(skew_out).skew()) < abs(pd.Series(skew_arr.ravel()).skew())

    win = QuantileWinsorizer(0.05, 0.95).fit(np.array([[1.0], [2.0], [100.0]]))
    transformed = win.transform(np.array([[1000.0], [-50.0]]))
    assert transformed[0, 0] <= 100.0
    assert transformed[1, 0] >= 1.0

    rcg = RareCategoryGrouper(min_freq=0.30).fit(np.array([["A"], ["A"], ["A"], ["B"]], dtype=object))
    out = rcg.transform(np.array([["A"], ["B"], ["UNSEEN"]], dtype=object))
    assert out[0, 0] == "A"
    assert out[1, 0] == "OTHER_RARE"
    assert out[2, 0] == "OTHER_RARE"


def test_end_to_end_calibration_profit_and_explainability():
    raw = _make_synthetic_raw_lc(300)
    matured = prepare_matured_dataframe(raw, ["Fully Paid"], ["Charged Off"])
    tr, va, te = chronological_oot_split(matured, train_frac=0.60, val_frac=0.20)
    X_tr, y_tr, meta_tr = split_features_target_meta(tr)
    X_va, y_va, meta_va = split_features_target_meta(va)
    X_te, y_te, meta_te = split_features_target_meta(te)

    lgd = compute_empirical_lgd(meta_tr, y_tr)
    pipe = build_model_pipelines(device="cpu", random_state=42)["lightgbm"]
    pipe.fit(X_tr, y_tr)

    cal_model, method, _ = fit_and_select_calibrator(pipe, X_va, y_va, methods=("sigmoid", "isotonic"))
    assert method in ("uncalibrated", "sigmoid", "isotonic")

    val_pd = cal_model.predict_proba(X_va)[:, 1]
    test_pd = cal_model.predict_proba(X_te)[:, 1]
    assert np.all((test_pd >= 0.0) & (test_pd <= 1.0))

    cf_val = compute_loan_cashflows(meta_va, lgd=lgd)
    cf_te = compute_loan_cashflows(meta_te, lgd=lgd)
    tau_star, _ = optimize_pd_threshold(y_va, val_pd, cf_val)
    policies = evaluate_business_policies(y_te, test_pd, cf_te, tau_star=tau_star)
    assert len(policies) == 4

    bundle = {
        "model": cal_model,
        "model_name": "lightgbm",
        "calibration_method": method,
        "tau_star": tau_star,
        "lgd": lgd,
        "annual_funding_cost_rate": 0.03,
        "manual_review_band_width": 0.03,
        "feature_schema": ORIGINATION_FEATURES,
    }
    engine = UnderwritingDecisionEngine(bundle)
    decision = engine.score_applicant(X_te.iloc[[0]])
    assert decision["decision"] in ("APPROVE", "MANUAL_REVIEW", "DECLINE")
    assert 0.0 <= decision["calibrated_pd"] <= 1.0
    assert isinstance(decision["ecoa_adverse_reasons"], list)
    assert "recommended_action" in decision["counterfactual_recourse"]


def test_psi_monitoring():
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, size=2000)
    same = rng.normal(0.0, 1.0, size=2000)
    shifted = rng.normal(2.5, 1.0, size=2000)

    assert compute_psi(ref, ref) == pytest.approx(0.0, abs=1e-6)
    assert compute_psi(ref, same) < 0.05
    assert compute_psi(ref, shifted) > 0.25


def test_smote_pipelines_fit_without_leakage():
    raw = _make_synthetic_raw_lc(300)
    matured = prepare_matured_dataframe(raw, ["Fully Paid"], ["Charged Off"])
    tr, va, _ = chronological_oot_split(matured, train_frac=0.60, val_frac=0.20)
    X_tr, y_tr, _ = split_features_target_meta(tr)
    X_va, _, _ = split_features_target_meta(va)

    smote_pipes = build_smote_model_pipelines(device="cpu", random_state=42)
    assert set(smote_pipes.keys()) == {
        "smote_logistic_regression",
        "smote_hist_gradient_boosting",
        "smote_lightgbm",
        "smote_xgboost",
    }
    lr_smote = smote_pipes["smote_logistic_regression"]
    lr_smote.fit(X_tr, y_tr)
    va_pd = lr_smote.predict_proba(X_va)[:, 1]
    assert len(va_pd) == len(X_va)
    assert np.all((va_pd >= 0.0) & (va_pd <= 1.0))


def test_voting_ensemble_calibration_and_shap_explainability():
    raw = _make_synthetic_raw_lc(300)
    matured = prepare_matured_dataframe(raw, ["Fully Paid"], ["Charged Off"])
    tr, va, te = chronological_oot_split(matured, train_frac=0.60, val_frac=0.20)
    X_tr, y_tr, meta_tr = split_features_target_meta(tr)
    X_va, y_va, _ = split_features_target_meta(va)
    X_te, _, _ = split_features_target_meta(te)

    lgd = compute_empirical_lgd(meta_tr, y_tr)
    ens = build_voting_ensemble(device="cpu", random_state=42)
    ens.fit(X_tr, y_tr)
    cal_ens, method, _ = fit_and_select_calibrator(ens, X_va, y_va, methods=("sigmoid",))

    bundle = {
        "model": cal_ens,
        "model_name": "ensemble_gbdt_lr",
        "calibration_method": method,
        "tau_star": 0.35,
        "lgd": lgd,
        "annual_funding_cost_rate": 0.03,
        "manual_review_band_width": 0.03,
        "feature_schema": ORIGINATION_FEATURES,
    }
    engine = UnderwritingDecisionEngine(bundle)
    decision = engine.score_applicant(X_te.iloc[[0]])
    assert 0.0 <= decision["calibrated_pd"] <= 1.0
    assert isinstance(decision["ecoa_adverse_reasons"], list)
