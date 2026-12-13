"""Population Stability Index (PSI) drift monitoring for features and predicted PDs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_psi(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference (`expected`) and target (`actual`)."""
    exp_arr = pd.to_numeric(pd.Series(expected), errors="coerce").dropna().to_numpy(dtype=float)
    act_arr = pd.to_numeric(pd.Series(actual), errors="coerce").dropna().to_numpy(dtype=float)

    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp_arr, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    exp_pct = np.clip(exp_counts / len(exp_arr), eps, None)
    act_pct = np.clip(act_counts / len(act_arr), eps, None)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(psi, 0.0)


def psi_status(psi_value: float) -> str:
    """Classify PSI according to standard credit-risk monitoring thresholds."""
    if psi_value < 0.10:
        return "Stable"
    if psi_value < 0.25:
        return "Moderate Shift"
    return "Significant Shift"


def compute_drift_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_pd: np.ndarray,
    test_pd: np.ndarray,
    features: list[str],
) -> pd.DataFrame:
    """Compute PSI across calibrated PD scores and key numeric origination features."""
    rows = [
        {
            "variable": "predicted_pd",
            "psi": compute_psi(train_pd, test_pd),
        }
    ]
    for feat in features:
        if feat in train_df.columns and feat in test_df.columns:
            rows.append(
                {
                    "variable": feat,
                    "psi": compute_psi(train_df[feat], test_df[feat]),
                }
            )

    report = pd.DataFrame(rows)
    report["status"] = report["psi"].apply(psi_status)
    return report.sort_values("psi", ascending=False).reset_index(drop=True)
