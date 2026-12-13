"""Native vs. SMOTE overfitting audit and leakage-free hyperparameter tuning runner."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from credit_risk.business_metrics import (
    compute_loan_cashflows,
    evaluate_business_policies,
    optimize_pd_threshold,
)
from credit_risk.calibration import expected_calibration_error, fit_and_select_calibrator
from credit_risk.config import detect_device, load_config, resolve_paths
from credit_risk.data import (
    chronological_oot_split,
    compute_empirical_lgd,
    load_and_prepare_dataset,
    split_features_target_meta,
)
from credit_risk.features import CreditFeatureEngineer, build_preprocessor
from credit_risk.models import (
    build_model_pipelines,
    build_smote_model_pipelines,
    build_voting_ensemble,
)


def _eval_split_metrics(
    model_name: str,
    group: str,
    y_train: pd.Series,
    tr_pd: np.ndarray,
    y_val: pd.Series,
    va_pd: np.ndarray,
    y_test: pd.Series,
    te_pd: np.ndarray,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tr_auc = float(roc_auc_score(y_train, tr_pd))
    va_auc = float(roc_auc_score(y_val, va_pd))
    te_auc = float(roc_auc_score(y_test, te_pd))

    tr_pr = float(average_precision_score(y_train, tr_pd))
    va_pr = float(average_precision_score(y_val, va_pd))
    te_pr = float(average_precision_score(y_test, te_pd))

    return {
        "model": model_name,
        "group": group,
        "train_roc_auc": tr_auc,
        "val_roc_auc": va_auc,
        "oot_roc_auc": te_auc,
        "overfit_gap_auc": tr_auc - va_auc,
        "train_pr_auc": tr_pr,
        "val_pr_auc": va_pr,
        "oot_pr_auc": te_pr,
        "overfit_gap_pr": tr_pr - va_pr,
        "val_brier": float(brier_score_loss(y_val, va_pd)),
        "val_ece": expected_calibration_error(y_val, va_pd, n_bins=10),
        "oot_brier": float(brier_score_loss(y_test, te_pd)),
        "oot_ece": expected_calibration_error(y_test, te_pd, n_bins=10),
        "params": params or {},
    }


def _build_candidate_grid(device: str, random_state: int) -> list[dict[str, Any]]:
    """Curated hyperparameter grid across LR, LightGBM, XGBoost, and SMOTE+Trees."""
    candidates: list[dict[str, Any]] = []

    for c_val in [0.01, 0.05, 0.1, 0.5, 2.0]:
        candidates.append(
            {
                "family": "logistic_regression",
                "is_smote": False,
                "scale": True,
                "params": {"C": c_val, "max_iter": 1000, "random_state": random_state},
            }
        )

    lgbm_configs = [
        {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "max_depth": 4, "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 23, "max_depth": 5, "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 23, "max_depth": 5, "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6, "min_child_samples": 150, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 10.0},
        {"n_estimators": 500, "learning_rate": 0.02, "num_leaves": 31, "max_depth": -1, "min_child_samples": 150, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 2.0, "reg_lambda": 10.0},
        {"n_estimators": 700, "learning_rate": 0.02, "num_leaves": 23, "max_depth": 5, "min_child_samples": 150, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 2.0, "reg_lambda": 10.0},
        {"n_estimators": 700, "learning_rate": 0.02, "num_leaves": 31, "max_depth": 6, "min_child_samples": 200, "subsample": 0.7, "colsample_bytree": 0.6, "reg_alpha": 5.0, "reg_lambda": 15.0},
        {"n_estimators": 500, "learning_rate": 0.03, "num_leaves": 15, "max_depth": 4, "min_child_samples": 200, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 5.0, "reg_lambda": 15.0},
        {"n_estimators": 700, "learning_rate": 0.03, "num_leaves": 31, "max_depth": 5, "min_child_samples": 100, "subsample": 0.7, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 10.0},
        {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "max_depth": 5, "min_child_samples": 100, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 5.0},
        {"n_estimators": 700, "learning_rate": 0.02, "num_leaves": 45, "max_depth": 6, "min_child_samples": 200, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 2.0, "reg_lambda": 15.0},
        {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "max_depth": -1, "min_child_samples": 50, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 1.0},
    ]
    for p in lgbm_configs:
        candidates.append(
            {
                "family": "lightgbm",
                "is_smote": False,
                "scale": False,
                "params": {**p, "subsample_freq": 1, "random_state": random_state, "n_jobs": -1, "verbose": -1},
            }
        )

    xgb_configs = [
        {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 4, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 10.0},
        {"n_estimators": 700, "learning_rate": 0.02, "max_depth": 4, "min_child_weight": 100, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 2.0, "reg_lambda": 10.0},
        {"n_estimators": 700, "learning_rate": 0.02, "max_depth": 5, "min_child_weight": 100, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 2.0, "reg_lambda": 10.0},
        {"n_estimators": 700, "learning_rate": 0.02, "max_depth": 5, "min_child_weight": 150, "subsample": 0.7, "colsample_bytree": 0.6, "reg_alpha": 5.0, "reg_lambda": 15.0},
        {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 100, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 2.0, "reg_lambda": 15.0},
        {"n_estimators": 700, "learning_rate": 0.03, "max_depth": 4, "min_child_weight": 100, "subsample": 0.7, "colsample_bytree": 0.7, "reg_alpha": 1.0, "reg_lambda": 10.0},
        {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 5.0},
        {"n_estimators": 500, "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 150, "subsample": 0.8, "colsample_bytree": 0.6, "reg_alpha": 5.0, "reg_lambda": 15.0},
        {"n_estimators": 700, "learning_rate": 0.03, "max_depth": 5, "min_child_weight": 150, "subsample": 0.8, "colsample_bytree": 0.7, "reg_alpha": 5.0, "reg_lambda": 15.0},
        {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 5, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 1.0},
    ]
    for p in xgb_configs:
        candidates.append(
            {
                "family": "xgboost",
                "is_smote": False,
                "scale": False,
                "params": {
                    **p,
                    "tree_method": "hist",
                    "device": device,
                    "eval_metric": "logloss",
                    "random_state": random_state,
                    "n_jobs": -1,
                },
            }
        )

    # Strongly regularized SMOTE + Tree configs
    for p in lgbm_configs[:2]:
        candidates.append(
            {
                "family": "smote_lightgbm",
                "is_smote": True,
                "scale": False,
                "params": {**p, "subsample_freq": 1, "random_state": random_state, "n_jobs": -1, "verbose": -1},
            }
        )
    for p in xgb_configs[:2]:
        candidates.append(
            {
                "family": "smote_xgboost",
                "is_smote": True,
                "scale": False,
                "params": {
                    **p,
                    "tree_method": "hist",
                    "device": device,
                    "eval_metric": "logloss",
                    "random_state": random_state,
                    "n_jobs": -1,
                },
            }
        )

    return candidates


def _instantiate_classifier(family: str, params: dict[str, Any]):
    if family == "logistic_regression":
        return LogisticRegression(**params)
    if family in ("lightgbm", "smote_lightgbm"):
        return LGBMClassifier(**params)
    if family in ("xgboost", "smote_xgboost"):
        return XGBClassifier(**params)
    raise ValueError(f"Unknown family: {family}")


def _build_full_pipeline_from_candidate(cand: dict[str, Any], random_state: int):
    clf = _instantiate_classifier(cand["family"], cand["params"])
    steps: list[tuple[str, Any]] = [
        ("feature_engineer", CreditFeatureEngineer()),
        ("preprocessor", build_preprocessor(scale_numeric=bool(cand["scale"]))),
    ]
    if cand["is_smote"]:
        steps.append(("smote", SMOTE(random_state=random_state)))
        steps.append(("classifier", clf))
        return ImbPipeline(steps=steps)
    steps.append(("classifier", clf))
    return Pipeline(steps=steps)


def run_experiments(config_path: str | Path | None = None) -> dict[str, Any]:
    """Run Stage 1 (Native vs SMOTE audit), Stage 2 (Tuning), and Stage 3 (Calibration & Profit)."""
    cfg = load_config(config_path)
    paths = resolve_paths(cfg)
    device = detect_device(cfg["modeling"]["device"])
    seed = int(cfg["modeling"]["random_state"])

    print(f"[1/4] Loading matured LendingClub data & chronological OOT split (device={device})...")
    df = load_and_prepare_dataset(cfg, paths)
    train_df, val_df, test_df = chronological_oot_split(
        df,
        train_frac=float(cfg["data"]["train_frac"]),
        val_frac=float(cfg["data"]["val_frac"]),
    )

    X_train, y_train, meta_train = split_features_target_meta(train_df)
    X_val, y_val, meta_val = split_features_target_meta(val_df)
    X_test, y_test, meta_test = split_features_target_meta(test_df)

    lgd = compute_empirical_lgd(meta_train, y_train)
    funding_rate = float(cfg["business"]["annual_funding_cost_rate"])
    cashflows_val = compute_loan_cashflows(meta_val, lgd=lgd, annual_funding_cost_rate=funding_rate)
    cashflows_test = compute_loan_cashflows(meta_test, lgd=lgd, annual_funding_cost_rate=funding_rate)

    # ------------------------------------------------------------------
    # Stage 1: Native vs. SMOTE Train / Val / OOT Test Overfitting Audit
    # ------------------------------------------------------------------
    print("[2/4] Stage 1: Fitting 4 Native + 4 SMOTE pipelines to inspect overfitting & calibration...")
    native_pipes = build_model_pipelines(device=device, random_state=seed)
    smote_pipes = build_smote_model_pipelines(device=device, random_state=seed)

    stage1_rows: list[dict[str, Any]] = []
    fitted_smote: dict[str, Any] = {}

    for group_label, pipe_dict in [("Native", native_pipes), ("SMOTE", smote_pipes)]:
        for name, pipe in pipe_dict.items():
            t0 = time.time()
            pipe.fit(X_train, y_train)
            tr_pd = pipe.predict_proba(X_train)[:, 1]
            va_pd = pipe.predict_proba(X_val)[:, 1]
            te_pd = pipe.predict_proba(X_test)[:, 1]
            row = _eval_split_metrics(name, group_label, y_train, tr_pd, y_val, va_pd, y_test, te_pd)
            row["fit_seconds"] = round(time.time() - t0, 1)
            stage1_rows.append(row)
            if group_label == "SMOTE":
                fitted_smote[name] = pipe
            print(
                f"      {name:<28} Train={row['train_roc_auc']:.4f} | Val={row['val_roc_auc']:.4f} "
                f"| OOT={row['oot_roc_auc']:.4f} | Gap={row['overfit_gap_auc']:+.4f} "
                f"| OOT_ECE={row['oot_ece']:.4f} ({row['fit_seconds']}s)"
            )

    stage1_df = pd.DataFrame(stage1_rows).sort_values("val_roc_auc", ascending=False).reset_index(drop=True)

    # Also test calibrating the best SMOTE model on Validation
    smote_rows = [r for r in stage1_rows if r["group"] == "SMOTE"]
    best_smote_name = max(smote_rows, key=lambda r: r["val_roc_auc"])["model"]
    cal_smote_model, smote_cal_method, _ = fit_and_select_calibrator(
        fitted_smote[best_smote_name],
        X_val,
        y_val,
        methods=tuple(cfg["modeling"]["calibration_methods"]),
        random_state=seed,
    )
    cal_smote_va = cal_smote_model.predict_proba(X_val)[:, 1]
    cal_smote_te = cal_smote_model.predict_proba(X_test)[:, 1]
    cal_smote_tr = cal_smote_model.predict_proba(X_train)[:, 1]
    cal_smote_row = _eval_split_metrics(
        f"{best_smote_name}_calibrated ({smote_cal_method})",
        "SMOTE+Cal",
        y_train,
        cal_smote_tr,
        y_val,
        cal_smote_va,
        y_test,
        cal_smote_te,
    )
    smote_tau, _ = optimize_pd_threshold(y_val, cal_smote_va, cashflows_val)
    smote_policies = evaluate_business_policies(y_test, cal_smote_te, cashflows_test, tau_star=smote_tau)

    # ------------------------------------------------------------------
    # Stage 2: Leakage-Free Hyperparameter Tuning (Ranked on Val ROC-AUC)
    # ------------------------------------------------------------------
    print("[3/4] Stage 2: Hyperparameter tuning across LR, LightGBM, XGBoost & SMOTE+Trees...")
    fe = CreditFeatureEngineer()
    X_tr_eng = fe.fit_transform(X_train)
    X_va_eng = fe.transform(X_val)
    X_te_eng = fe.transform(X_test)

    prep_unscaled = build_preprocessor(scale_numeric=False)
    X_tr_u = prep_unscaled.fit_transform(X_tr_eng, y_train)
    X_va_u = prep_unscaled.transform(X_va_eng)
    X_te_u = prep_unscaled.transform(X_te_eng)

    prep_scaled = build_preprocessor(scale_numeric=True)
    X_tr_s = prep_scaled.fit_transform(X_tr_eng, y_train)
    X_va_s = prep_scaled.transform(X_va_eng)
    X_te_s = prep_scaled.transform(X_te_eng)

    smote = SMOTE(random_state=seed)
    X_tr_smote, y_tr_smote = smote.fit_resample(X_tr_u, y_train)

    candidates = _build_candidate_grid(device=device, random_state=seed)
    tuning_rows: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates, start=1):
        fam = cand["family"]
        clf = _instantiate_classifier(fam, cand["params"])

        if cand["scale"]:
            X_fit, y_fit, X_v, X_t, X_tr_eval = X_tr_s, y_train, X_va_s, X_te_s, X_tr_s
        elif cand["is_smote"]:
            X_fit, y_fit, X_v, X_t, X_tr_eval = X_tr_smote, y_tr_smote, X_va_u, X_te_u, X_tr_u
        else:
            X_fit, y_fit, X_v, X_t, X_tr_eval = X_tr_u, y_train, X_va_u, X_te_u, X_tr_u

        clf.fit(X_fit, y_fit)
        tr_pd = clf.predict_proba(X_tr_eval)[:, 1]
        va_pd = clf.predict_proba(X_v)[:, 1]
        te_pd = clf.predict_proba(X_t)[:, 1]

        row = _eval_split_metrics(
            f"{fam}#{idx}",
            "SMOTE_Tuned" if cand["is_smote"] else "Native_Tuned",
            y_train,
            tr_pd,
            y_val,
            va_pd,
            y_test,
            te_pd,
            params=cand["params"],
        )
        row["family"] = fam
        row["candidate_idx"] = idx - 1
        tuning_rows.append(row)

    tuning_df = pd.DataFrame(tuning_rows).sort_values("val_roc_auc", ascending=False).reset_index(drop=True)
    best_per_family_df = (
        tuning_df.sort_values("val_roc_auc", ascending=False)
        .groupby("family", as_index=False)
        .first()
        .sort_values("val_roc_auc", ascending=False)
        .reset_index(drop=True)
    )

    best_cand_idx = int(tuning_df.loc[0, "candidate_idx"])
    best_cand = candidates[best_cand_idx]

    # ------------------------------------------------------------------
    # Stage 3: Calibrate & Profit-Test Overall Best Tuned Model
    # ------------------------------------------------------------------
    print(f"[4/4] Stage 3: Calibrating overall best tuned model ({best_cand['family']}) & evaluating OOT profit...")
    best_tuned_pipe = _build_full_pipeline_from_candidate(best_cand, random_state=seed)
    best_tuned_pipe.fit(X_train, y_train)

    cal_tuned_model, tuned_cal_method, _ = fit_and_select_calibrator(
        best_tuned_pipe,
        X_val,
        y_val,
        methods=tuple(cfg["modeling"]["calibration_methods"]),
        random_state=seed,
    )
    cal_va_pd = cal_tuned_model.predict_proba(X_val)[:, 1]
    cal_te_pd = cal_tuned_model.predict_proba(X_test)[:, 1]
    cal_tr_pd = cal_tuned_model.predict_proba(X_train)[:, 1]

    cal_tuned_row = _eval_split_metrics(
        f"{best_cand['family']}_tuned_calibrated ({tuned_cal_method})",
        "Champion_Tuned+Cal",
        y_train,
        cal_tr_pd,
        y_val,
        cal_va_pd,
        y_test,
        cal_te_pd,
        params=best_cand["params"],
    )

    tuned_tau_star, _ = optimize_pd_threshold(y_val, cal_va_pd, cashflows_val)
    tuned_policies_df = evaluate_business_policies(y_test, cal_te_pd, cashflows_test, tau_star=tuned_tau_star)

    cols_print = [
        "model",
        "group",
        "train_roc_auc",
        "val_roc_auc",
        "oot_roc_auc",
        "overfit_gap_auc",
        "val_pr_auc",
        "oot_pr_auc",
        "oot_brier",
        "oot_ece",
    ]
    print("\n=== Stage 1: Native vs. SMOTE Overfitting Audit (Train / Val / OOT Test) ===")
    print(stage1_df[cols_print].to_string(index=False))

    print("\n=== Stage 2: Best Tuned Config Per Family (Selected by Val ROC-AUC) ===")
    print(best_per_family_df[cols_print].to_string(index=False))

    print("\n=== Stage 3: Calibrated Tuned Champion vs. Calibrated Best SMOTE ===")
    compare_df = pd.DataFrame([cal_tuned_row, cal_smote_row])[cols_print]
    print(compare_df.to_string(index=False))

    print(f"\n=== Tuned Champion OOT Profit Policies (tau*={tuned_tau_star:.3f}) ===")
    print(tuned_policies_df.to_string(index=False))

    payload = {
        "stage1_native_vs_smote": stage1_df.drop(columns=["params"]).to_dict(orient="records"),
        "stage1_best_smote_calibrated": {k: v for k, v in cal_smote_row.items() if k != "params"},
        "stage1_best_smote_oot_policies": smote_policies.to_dict(orient="records"),
        "stage2_best_per_family": best_per_family_df.drop(columns=["candidate_idx"]).to_dict(orient="records"),
        "stage2_all_candidates": tuning_df.drop(columns=["candidate_idx"]).to_dict(orient="records"),
        "stage3_best_tuned_calibrated": cal_tuned_row,
        "stage3_best_tuned_tau_star": float(tuned_tau_star),
        "stage3_best_tuned_oot_policies": tuned_policies_df.to_dict(orient="records"),
    }

    out_path = paths.artifacts_dir / "experiment_smote_tuning.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved full experiment report to: {out_path}")
    return payload


def run_skew_feature_ablation(config_path: str | Path | None = None) -> dict[str, Any]:
    """Compare transform_skewed=False vs transform_skewed=True and single models vs VotingEnsemble."""
    cfg = load_config(config_path)
    paths = resolve_paths(cfg)
    device = detect_device(cfg["modeling"]["device"])
    seed = int(cfg["modeling"]["random_state"])

    df = load_and_prepare_dataset(cfg, paths)
    train_df, val_df, test_df = chronological_oot_split(
        df,
        train_frac=float(cfg["data"]["train_frac"]),
        val_frac=float(cfg["data"]["val_frac"]),
    )
    X_train, y_train, _ = split_features_target_meta(train_df)
    X_val, y_val, _ = split_features_target_meta(val_df)
    X_test, y_test, _ = split_features_target_meta(test_df)

    rows: list[dict[str, Any]] = []
    for skew_flag, label in [(False, "NoSkewTransform"), (True, "WithYeoJohnson")]:
        pipes = build_model_pipelines(device=device, random_state=seed, transform_skewed=skew_flag)
        for name, pipe in pipes.items():
            pipe.fit(X_train, y_train)
            tr_pd = pipe.predict_proba(X_train)[:, 1]
            va_pd = pipe.predict_proba(X_val)[:, 1]
            te_pd = pipe.predict_proba(X_test)[:, 1]
            rows.append(_eval_split_metrics(name, label, y_train, tr_pd, y_val, va_pd, y_test, te_pd))

    ens = build_voting_ensemble(device=device, random_state=seed, transform_skewed=True)
    ens.fit(X_train, y_train)
    rows.append(
        _eval_split_metrics(
            "ensemble_gbdt_lr",
            "WithYeoJohnson",
            y_train,
            ens.predict_proba(X_train)[:, 1],
            y_val,
            ens.predict_proba(X_val)[:, 1],
            y_test,
            ens.predict_proba(X_test)[:, 1],
        )
    )

    ablation_df = pd.DataFrame(rows)[
        ["model", "group", "train_roc_auc", "val_roc_auc", "oot_roc_auc", "overfit_gap_auc", "val_pr_auc", "oot_pr_auc"]
    ].sort_values("val_roc_auc", ascending=False)
    print("\n=== Skewness Transform + EDA Features + Ensemble Ablation ===")
    print(ablation_df.to_string(index=False))

    out_path = paths.artifacts_dir / "experiment_skew_ablation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    return {"ablation": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run credit-risk experiments.")
    parser.add_argument("--ablation", action="store_true", help="Run skewness & EDA feature ablation.")
    args = parser.parse_args()
    if args.ablation:
        run_skew_feature_ablation()
    else:
        run_experiments()


if __name__ == "__main__":
    main()
