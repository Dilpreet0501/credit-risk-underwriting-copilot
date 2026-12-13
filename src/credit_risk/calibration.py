"""Probability calibration, ECE, Brier score, and reliability curve utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover
    FrozenEstimator = None


def expected_calibration_error(y_true: np.ndarray | pd.Series, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for idx in range(n_bins):
        lo, hi = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        if np.any(mask):
            acc = float(np.mean(y_t[mask]))
            conf = float(np.mean(y_p[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def calibration_metrics(y_true: np.ndarray | pd.Series, y_prob: np.ndarray) -> dict[str, float]:
    """Return Brier Score, Log-Loss, and ECE for probability predictions."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    return {
        "brier_score": float(brier_score_loss(y_t, y_p)),
        "log_loss": float(log_loss(y_t, y_p)),
        "ece": expected_calibration_error(y_t, y_p, n_bins=10),
    }


def _logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-7, 1.0 - 1e-7)
    return np.log(p_c / (1.0 - p_c))


def fit_and_select_calibrator(
    fitted_pipeline: BaseEstimator,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    methods: tuple[str, ...] = ("sigmoid", "isotonic"),
    random_state: int = 42,
) -> tuple[BaseEstimator, str, pd.DataFrame]:
    """Compare uncalibrated vs sigmoid vs isotonic out-of-sample on validation folds,
    select the lowest log-loss method, and fit the winner on the full validation set.
    """
    raw_val_proba = np.clip(fitted_pipeline.predict_proba(X_val)[:, 1], 1e-7, 1.0 - 1e-7)
    y_arr = np.asarray(y_val, dtype=int)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)
    oof_preds: dict[str, np.ndarray] = {"uncalibrated": raw_val_proba.copy()}

    for method in methods:
        oof = np.zeros_like(raw_val_proba)
        for tr_idx, va_idx in skf.split(raw_val_proba, y_arr):
            if method == "sigmoid":
                lr = LogisticRegression(C=1e6, solver="lbfgs")
                lr.fit(_logit(raw_val_proba[tr_idx]).reshape(-1, 1), y_arr[tr_idx])
                oof[va_idx] = lr.predict_proba(_logit(raw_val_proba[va_idx]).reshape(-1, 1))[:, 1]
            elif method == "isotonic":
                iso = IsotonicRegression(out_of_bounds="clip")
                iso.fit(raw_val_proba[tr_idx], y_arr[tr_idx])
                oof[va_idx] = iso.predict(raw_val_proba[va_idx])
            else:
                raise ValueError(f"Unsupported calibration method: {method}")
        oof_preds[method] = np.clip(oof, 1e-7, 1.0 - 1e-7)

    comparison_rows = []
    for name, probs in oof_preds.items():
        m = calibration_metrics(y_arr, probs)
        comparison_rows.append({"method": name, **m})
    comparison_df = pd.DataFrame(comparison_rows).sort_values(["log_loss", "brier_score"]).reset_index(drop=True)

    best_method = str(comparison_df.loc[0, "method"])
    if best_method == "uncalibrated":
        return fitted_pipeline, "uncalibrated", comparison_df

    if FrozenEstimator is not None:
        calibrator = CalibratedClassifierCV(estimator=FrozenEstimator(fitted_pipeline), method=best_method)
    else:  # pragma: no cover
        calibrator = CalibratedClassifierCV(estimator=fitted_pipeline, method=best_method, cv="prefit")

    calibrator.fit(X_val, y_val)
    return calibrator, best_method, comparison_df


def get_reliability_curve(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean_predicted_prob, fraction_of_positives) using quantile binning."""
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    return mean_pred, frac_pos
