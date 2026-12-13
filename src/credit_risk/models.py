"""Leakage-free model pipelines and chronological TimeSeriesSplit cross-validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from credit_risk.features import CreditFeatureEngineer, build_preprocessor


def build_grade_baseline_pipeline(random_state: int = 42) -> Pipeline:
    """Benchmark Logistic Regression trained solely on LendingClub's internal `lc_grade`."""
    return Pipeline(
        steps=[
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ("classifier", LogisticRegression(C=1.0, max_iter=500, random_state=random_state)),
        ]
    )


def build_model_pipelines(
    device: str = "cpu",
    random_state: int = 42,
    transform_skewed: bool = True,
) -> dict[str, Pipeline]:
    """Return unresampled, leakage-free end-to-end pipelines for credit default probability modeling."""
    lr_pipe = Pipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=True, transform_skewed=transform_skewed)),
            ("classifier", LogisticRegression(C=0.5, max_iter=1000, random_state=random_state)),
        ]
    )

    hgb_pipe = Pipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=False, transform_skewed=transform_skewed)),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_depth=6,
                    learning_rate=0.05,
                    max_iter=300,
                    l2_regularization=1.0,
                    early_stopping=True,
                    random_state=random_state,
                ),
            ),
        ]
    )

    lgbm_pipe = Pipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=False, transform_skewed=transform_skewed)),
            (
                "classifier",
                LGBMClassifier(
                    n_estimators=700,
                    learning_rate=0.03,
                    num_leaves=31,
                    max_depth=5,
                    min_child_samples=100,
                    subsample=0.7,
                    subsample_freq=1,
                    colsample_bytree=0.7,
                    reg_alpha=1.0,
                    reg_lambda=10.0,
                    random_state=random_state,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )

    xgb_pipe = Pipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=False, transform_skewed=transform_skewed)),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=700,
                    learning_rate=0.03,
                    max_depth=5,
                    min_child_weight=150,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    reg_alpha=5.0,
                    reg_lambda=15.0,
                    tree_method="hist",
                    device=device,
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return {
        "logistic_regression": lr_pipe,
        "hist_gradient_boosting": hgb_pipe,
        "lightgbm": lgbm_pipe,
        "xgboost": xgb_pipe,
    }


def build_voting_ensemble(
    device: str = "cpu",
    random_state: int = 42,
    transform_skewed: bool = True,
) -> VotingClassifier:
    """Soft-voting ensemble blending XGBoost, LightGBM, HistGB, and Logistic Regression."""
    pipes = build_model_pipelines(device=device, random_state=random_state, transform_skewed=transform_skewed)
    return VotingClassifier(
        estimators=[
            ("xgboost", pipes["xgboost"]),
            ("lightgbm", pipes["lightgbm"]),
            ("hist_gradient_boosting", pipes["hist_gradient_boosting"]),
            ("logistic_regression", pipes["logistic_regression"]),
        ],
        voting="soft",
        weights=[0.35, 0.35, 0.20, 0.10],
    )


def build_smote_model_pipelines(device: str = "cpu", random_state: int = 42) -> dict[str, ImbPipeline]:
    """Return SMOTE-resampled end-to-end ImbPipelines where SMOTE runs strictly on training folds."""
    lr_smote = ImbPipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("smote", SMOTE(random_state=random_state)),
            ("classifier", LogisticRegression(C=0.5, max_iter=1000, random_state=random_state)),
        ]
    )

    hgb_smote = ImbPipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("smote", SMOTE(random_state=random_state)),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_depth=6,
                    learning_rate=0.05,
                    max_iter=300,
                    l2_regularization=1.0,
                    early_stopping=True,
                    random_state=random_state,
                ),
            ),
        ]
    )

    lgbm_smote = ImbPipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("smote", SMOTE(random_state=random_state)),
            (
                "classifier",
                LGBMClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=31,
                    min_child_samples=50,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    random_state=random_state,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )

    xgb_smote = ImbPipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("smote", SMOTE(random_state=random_state)),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=400,
                    learning_rate=0.05,
                    max_depth=5,
                    min_child_weight=20,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    tree_method="hist",
                    device=device,
                    eval_metric="logloss",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return {
        "smote_logistic_regression": lr_smote,
        "smote_hist_gradient_boosting": hgb_smote,
        "smote_lightgbm": lgbm_smote,
        "smote_xgboost": xgb_smote,
    }


def evaluate_time_series_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 4,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run expanding-window TimeSeriesSplit CV where all preprocessing fits strictly inside each fold."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rows: list[dict[str, float]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(tscv.split(X_train), start=1):
        est = clone(pipeline)
        X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_va, y_va = X_train.iloc[va_idx], y_train.iloc[va_idx]

        est.fit(X_tr, y_tr)
        va_proba = est.predict_proba(X_va)[:, 1]

        rows.append(
            {
                "fold": fold_idx,
                "n_train": int(len(tr_idx)),
                "n_val": int(len(va_idx)),
                "roc_auc": float(roc_auc_score(y_va, va_proba)),
                "pr_auc": float(average_precision_score(y_va, va_proba)),
                "brier_score": float(brier_score_loss(y_va, va_proba)),
                "log_loss": float(log_loss(y_va, va_proba)),
            }
        )

    fold_df = pd.DataFrame(rows)
    summary = {
        "cv_roc_auc_mean": float(fold_df["roc_auc"].mean()),
        "cv_roc_auc_std": float(fold_df["roc_auc"].std()),
        "cv_pr_auc_mean": float(fold_df["pr_auc"].mean()),
        "cv_brier_mean": float(fold_df["brier_score"].mean()),
        "cv_log_loss_mean": float(fold_df["log_loss"].mean()),
    }
    return fold_df, summary
