"""End-to-end reproducible training, calibration, profit optimization, SHAP & PSI pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from credit_risk.business_metrics import (
    compute_credit_metrics,
    compute_loan_cashflows,
    evaluate_business_policies,
    optimize_pd_threshold,
)
from credit_risk.calibration import fit_and_select_calibrator, get_reliability_curve
from credit_risk.config import detect_device, load_config, resolve_paths
from credit_risk.data import (
    ORIGINATION_FEATURES,
    chronological_oot_split,
    compute_empirical_lgd,
    load_and_prepare_dataset,
    split_features_target_meta,
)
from credit_risk.explainability import compute_global_shap
from credit_risk.features import MODEL_RAW_NUMERIC_FEATURES
from credit_risk.models import (
    build_grade_baseline_pipeline,
    build_model_pipelines,
    build_voting_ensemble,
    evaluate_time_series_cv,
)
from credit_risk.monitoring import compute_drift_report


def _save_calibration_plot(
    y_test: pd.Series,
    raw_pd_test: np.ndarray,
    cal_pd_test: np.ndarray,
    cal_method: str,
    model_name: str,
    out_path: Path,
) -> None:
    plt.figure(figsize=(7, 6))
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfectly calibrated")

    m_raw, f_raw = get_reliability_curve(y_test, raw_pd_test, n_bins=10)
    plt.plot(m_raw, f_raw, "o-", label=f"{model_name} (uncalibrated)")

    m_cal, f_cal = get_reliability_curve(y_test, cal_pd_test, n_bins=10)
    plt.plot(m_cal, f_cal, "s-", label=f"{model_name} ({cal_method} calibrated)")

    plt.xlabel("Mean Predicted Probability of Default (PD)")
    plt.ylabel("Observed Default Frequency")
    plt.title("Out-of-Time Reliability Curve (Calibration)")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_roc_pr_plot(
    y_test: pd.Series,
    model_probs: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={auc:.4f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, lw=1.8, label=f"{name} (AP={ap:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("OOT Test ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_title("OOT Test Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_profit_curve(sweep_df: pd.DataFrame, tau_star: float, out_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(sweep_df["threshold"], sweep_df["total_profit_usd"] / 1e6, "b-", lw=2, label="Total Profit ($M)")
    ax1.axvline(tau_star, color="red", linestyle="--", label=f"Optimal cutoff tau* = {tau_star:.3f}")
    ax1.set_xlabel("PD Approval Threshold (Approve if PD <= threshold)")
    ax1.set_ylabel("Validation Realized Profit ($ Millions)", color="b")
    ax1.grid(alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(sweep_df["threshold"], sweep_df["approval_rate"] * 100, "g:", lw=1.8, label="Approval Rate (%)")
    ax2.set_ylabel("Approval Rate (%)", color="g")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")
    plt.title("Validation Profit & Approval Rate vs. PD Threshold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_shap_plot(importance_df: pd.DataFrame, out_path: Path, top_n: int = 18) -> None:
    top_df = importance_df.head(top_n).iloc[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(top_df["feature"], top_df["mean_abs_shap"], color="#2b6cb0")
    plt.xlabel("Mean |SHAP Value| (Impact on Log-Odds of Default)")
    plt.title(f"Top {top_n} Global Credit Risk Drivers (SHAP)")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_psi_plot(psi_df: pd.DataFrame, out_path: Path, top_n: int = 15) -> None:
    top_df = psi_df.head(top_n).iloc[::-1]
    colors = [
        "#c53030" if v >= 0.25 else ("#d69e2e" if v >= 0.10 else "#2f855a")
        for v in top_df["psi"]
    ]
    plt.figure(figsize=(9, 6))
    plt.barh(top_df["variable"], top_df["psi"], color=colors)
    plt.axvline(0.10, color="#d69e2e", linestyle="--", label="Moderate Shift (0.10)")
    plt.axvline(0.25, color="#c53030", linestyle="--", label="Significant Shift (0.25)")
    plt.xlabel("Population Stability Index (Train vs OOT Test)")
    plt.title("Feature & Score Drift Monitoring (PSI)")
    plt.legend(loc="lower right")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_training_pipeline(config_path: str | Path | None = None, force_rebuild_data: bool = False) -> dict:
    """Execute the full credit-risk training, calibration, optimization, and evaluation workflow."""
    cfg = load_config(config_path)
    paths = resolve_paths(cfg)
    device = detect_device(cfg["modeling"]["device"])
    seed = int(cfg["modeling"]["random_state"])

    print(f"[1/7] Loading & preparing LendingClub dataset (device={device})...")
    df = load_and_prepare_dataset(cfg, paths, force_rebuild=force_rebuild_data)

    print("[2/7] Executing chronological Out-of-Time (OOT) split...")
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

    print(
        f"      Train: {len(train_df):,} ({train_df['issue_d'].min():%Y-%m}..{train_df['issue_d'].max():%Y-%m}, "
        f"default={y_train.mean():.2%}) | "
        f"Val: {len(val_df):,} ({val_df['issue_d'].min():%Y-%m}..{val_df['issue_d'].max():%Y-%m}, "
        f"default={y_val.mean():.2%}) | "
        f"OOT Test: {len(test_df):,} ({test_df['issue_d'].min():%Y-%m}..{test_df['issue_d'].max():%Y-%m}, "
        f"default={y_test.mean():.2%})"
    )
    print(f"      Empirical Train LGD = {lgd:.4f}")

    print("[3/7] Running TimeSeriesSplit CV across candidate models (zero leakage)...")
    pipelines = build_model_pipelines(device=device, random_state=seed)
    cv_summaries = []
    for name, pipe in pipelines.items():
        _, summary = evaluate_time_series_cv(
            pipe, X_train, y_train, n_splits=int(cfg["modeling"]["cv_splits"])
        )
        cv_summaries.append({"model": name, **summary})
        print(
            f"      {name:<24} CV ROC-AUC={summary['cv_roc_auc_mean']:.4f} "
            f"| PR-AUC={summary['cv_pr_auc_mean']:.4f} | Brier={summary['cv_brier_mean']:.4f}"
        )

    cv_df = pd.DataFrame(cv_summaries).sort_values("cv_roc_auc_mean", ascending=False).reset_index(drop=True)

    print("[4/7] Fitting all candidates on full Train & benchmarking on OOT Test...")
    fitted_models = {}
    oot_model_rows = []
    oot_model_probs: dict[str, np.ndarray] = {}
    val_model_probs: dict[str, np.ndarray] = {}

    # Fit LC Grade-only baseline
    grade_baseline = build_grade_baseline_pipeline(random_state=seed)
    grade_baseline.fit(meta_train[["lc_grade"]], y_train)
    grade_val_pd = grade_baseline.predict_proba(meta_val[["lc_grade"]])[:, 1]
    grade_test_pd = grade_baseline.predict_proba(meta_test[["lc_grade"]])[:, 1]
    oot_model_probs["lc_grade_baseline"] = grade_test_pd
    oot_model_rows.append({"model": "lc_grade_baseline", **compute_credit_metrics(y_test, grade_test_pd)})

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe
        val_model_probs[name] = pipe.predict_proba(X_val)[:, 1]
        test_pd = pipe.predict_proba(X_test)[:, 1]
        oot_model_probs[name] = test_pd
        oot_model_rows.append({"model": name, **compute_credit_metrics(y_test, test_pd)})

    # Fit Soft-Voting Ensemble (XGBoost + LightGBM + HistGB + Logistic Regression)
    ensemble = build_voting_ensemble(device=device, random_state=seed)
    ensemble.fit(X_train, y_train)
    fitted_models["ensemble_gbdt_lr"] = ensemble
    val_model_probs["ensemble_gbdt_lr"] = ensemble.predict_proba(X_val)[:, 1]
    ens_test_pd = ensemble.predict_proba(X_test)[:, 1]
    oot_model_probs["ensemble_gbdt_lr"] = ens_test_pd
    oot_model_rows.append({"model": "ensemble_gbdt_lr", **compute_credit_metrics(y_test, ens_test_pd)})

    # Select winning model strictly from CV ROC-AUC (or validation ROC-AUC) — never from OOT Test!
    val_aucs = {name: float(roc_auc_score(y_val, probs)) for name, probs in val_model_probs.items()}
    best_model_name = max(val_aucs, key=val_aucs.get)
    best_base_model = fitted_models[best_model_name]
    print(f"      Selected champion base model via Validation ROC-AUC: {best_model_name} ({val_aucs[best_model_name]:.4f})")

    print("[5/7] Calibrating champion probabilities on Validation & optimizing Expected Profit cutoff...")
    calibrated_model, cal_method, cal_cv_df = fit_and_select_calibrator(
        best_base_model,
        X_val,
        y_val,
        methods=tuple(cfg["modeling"]["calibration_methods"]),
        random_state=seed,
    )
    cal_val_pd = calibrated_model.predict_proba(X_val)[:, 1]
    cal_test_pd = calibrated_model.predict_proba(X_test)[:, 1]
    cal_train_pd = calibrated_model.predict_proba(X_train)[:, 1]

    oot_model_probs[f"{best_model_name}_calibrated ({cal_method})"] = cal_test_pd
    oot_model_rows.append(
        {"model": f"{best_model_name}_calibrated ({cal_method})", **compute_credit_metrics(y_test, cal_test_pd)}
    )
    oot_metrics_df = pd.DataFrame(oot_model_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)

    tau_star, sweep_df = optimize_pd_threshold(y_val, cal_val_pd, cashflows_val)
    grade_tau_star, _ = optimize_pd_threshold(y_val, grade_val_pd, cashflows_val)
    print(f"      Calibration winner: {cal_method} | Optimal Profit Cutoff tau* = {tau_star:.3f}")

    policy_df = evaluate_business_policies(
        y_test=y_test,
        pd_test=cal_test_pd,
        cashflows_test=cashflows_test,
        tau_star=tau_star,
        grade_pd_test=grade_test_pd,
        grade_tau_star=grade_tau_star,
    )

    print("[6/7] Computing global SHAP risk drivers & PSI drift report...")
    _, _, shap_importance_df = compute_global_shap(
        calibrated_model,
        X_test,
        max_samples=int(cfg["explainability"]["shap_sample_size"]),
        random_state=seed,
    )

    psi_features = [f for f in MODEL_RAW_NUMERIC_FEATURES if f in X_train.columns]
    psi_df = compute_drift_report(X_train, X_test, cal_train_pd, cal_test_pd, psi_features)

    print("[7/7] Saving model bundle, reports, and plots to artifacts/...")
    _save_calibration_plot(
        y_test,
        oot_model_probs[best_model_name],
        cal_test_pd,
        cal_method,
        best_model_name,
        paths.plots_dir / "calibration_curve.png",
    )
    _save_roc_pr_plot(y_test, oot_model_probs, paths.plots_dir / "roc_pr_curves.png")
    _save_profit_curve(sweep_df, tau_star, paths.plots_dir / "profit_threshold_curve.png")
    _save_shap_plot(shap_importance_df, paths.plots_dir / "shap_summary.png")
    _save_psi_plot(psi_df, paths.plots_dir / "psi_drift.png")

    bundle = {
        "model": calibrated_model,
        "model_name": best_model_name,
        "calibration_method": cal_method,
        "tau_star": float(tau_star),
        "lgd": float(lgd),
        "annual_funding_cost_rate": funding_rate,
        "manual_review_band_width": float(cfg["business"]["manual_review_band_width"]),
        "feature_schema": ORIGINATION_FEATURES,
        "train_date_range": [f"{train_df['issue_d'].min():%Y-%m}", f"{train_df['issue_d'].max():%Y-%m}"],
        "val_date_range": [f"{val_df['issue_d'].min():%Y-%m}", f"{val_df['issue_d'].max():%Y-%m}"],
        "test_date_range": [f"{test_df['issue_d'].min():%Y-%m}", f"{test_df['issue_d'].max():%Y-%m}"],
    }
    joblib.dump(bundle, paths.artifacts_dir / "calibrated_model.joblib")

    metrics_payload = {
        "dataset": {
            "total_matured_rows": int(len(df)),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "oot_test_rows": int(len(test_df)),
            "train_default_rate": float(y_train.mean()),
            "val_default_rate": float(y_val.mean()),
            "oot_test_default_rate": float(y_test.mean()),
            "train_date_range": bundle["train_date_range"],
            "val_date_range": bundle["val_date_range"],
            "test_date_range": bundle["test_date_range"],
            "empirical_train_lgd": float(lgd),
        },
        "champion": {
            "model_name": best_model_name,
            "calibration_method": cal_method,
            "optimal_pd_threshold_tau_star": float(tau_star),
            "grade_baseline_threshold": float(grade_tau_star),
            "device_used": device,
        },
        "time_series_cv": cv_df.to_dict(orient="records"),
        "calibration_validation_cv": cal_cv_df.to_dict(orient="records"),
        "oot_test_models": oot_metrics_df.to_dict(orient="records"),
        "oot_business_policies": policy_df.to_dict(orient="records"),
        "top_shap_features": shap_importance_df.head(20).to_dict(orient="records"),
    }

    with open(paths.artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    with open(paths.artifacts_dir / "psi_report.json", "w", encoding="utf-8") as f:
        json.dump(psi_df.to_dict(orient="records"), f, indent=2)

    print("\n=== OOT Test Model Leaderboard ===")
    print(oot_metrics_df.to_string(index=False))
    print("\n=== OOT Test Business Policy Comparison ===")
    print(policy_df.to_string(index=False))
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train calibrated credit-risk underwriting pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--force-rebuild-data", action="store_true", help="Re-parse raw CSV into Parquet.")
    args = parser.parse_args()
    run_training_pipeline(config_path=args.config, force_rebuild_data=args.force_rebuild_data)


if __name__ == "__main__":
    main()
