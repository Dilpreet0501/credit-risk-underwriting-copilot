"""Credit-risk discrimination metrics and Expected Profit / Expected Loss business evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, roc_auc_score

from credit_risk.calibration import calibration_metrics


def compute_credit_metrics(y_true: np.ndarray | pd.Series, y_prob: np.ndarray) -> dict[str, float]:
    """Compute industry credit-risk metrics: ROC-AUC, Gini, KS, PR-AUC, Brier, Log-Loss, ECE."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)

    roc = float(roc_auc_score(y_arr, p_arr))
    gini = 2.0 * roc - 1.0
    ks = float(ks_2samp(p_arr[y_arr == 1], p_arr[y_arr == 0]).statistic)
    pr_auc = float(average_precision_score(y_arr, p_arr))
    cal = calibration_metrics(y_arr, p_arr)

    return {
        "roc_auc": roc,
        "gini": gini,
        "ks_statistic": ks,
        "pr_auc": pr_auc,
        **cal,
    }


def compute_loan_cashflows(
    meta_df: pd.DataFrame,
    lgd: float,
    annual_funding_cost_rate: float = 0.03,
) -> pd.DataFrame:
    """Estimate per-loan net profit if repaid vs principal loss if defaulted.

    Net profit if repaid = (scheduled installment * term - loan_amnt) - amortizing funding cost.
    Loss if defaulted = lgd * loan_amnt.
    """
    principal = pd.to_numeric(meta_df["loan_amnt"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    term = pd.to_numeric(meta_df["term"], errors="coerce").fillna(36.0).to_numpy(dtype=float)
    installment = pd.to_numeric(meta_df["installment"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    scheduled_interest = np.clip((installment * term) - principal, 0.0, None)
    # 0.55 approximates average outstanding principal over an amortizing installment schedule
    funding_cost = principal * annual_funding_cost_rate * (term / 12.0) * 0.55
    net_profit_if_paid = scheduled_interest - funding_cost
    loss_if_default = principal * lgd

    return pd.DataFrame(
        {
            "principal": principal,
            "net_profit_if_paid": net_profit_if_paid,
            "loss_if_default": loss_if_default,
        },
        index=meta_df.index,
    )


def realized_profit_vector(y_true: np.ndarray | pd.Series, cashflows: pd.DataFrame) -> np.ndarray:
    """Actual per-loan profit/loss vector given ground-truth default indicator."""
    y_arr = np.asarray(y_true, dtype=int)
    return np.where(
        y_arr == 0,
        cashflows["net_profit_if_paid"].to_numpy(dtype=float),
        -cashflows["loss_if_default"].to_numpy(dtype=float),
    )


def expected_profit_vector(pd_hat: np.ndarray, cashflows: pd.DataFrame) -> np.ndarray:
    """Expected per-loan profit E[Profit] = (1 - PD) * NetGain - PD * Loss."""
    p = np.asarray(pd_hat, dtype=float)
    gain = cashflows["net_profit_if_paid"].to_numpy(dtype=float)
    loss = cashflows["loss_if_default"].to_numpy(dtype=float)
    return (1.0 - p) * gain - p * loss


def optimize_pd_threshold(
    y_val: np.ndarray | pd.Series,
    pd_val: np.ndarray,
    cashflows_val: pd.DataFrame,
    min_thr: float = 0.05,
    max_thr: float = 0.55,
    n_steps: int = 101,
) -> tuple[float, pd.DataFrame]:
    """Sweep PD approval cutoffs on the Validation split to maximize realized portfolio profit."""
    y_arr = np.asarray(y_val, dtype=int)
    p_arr = np.asarray(pd_val, dtype=float)
    realized = realized_profit_vector(y_arr, cashflows_val)
    principals = cashflows_val["principal"].to_numpy(dtype=float)

    thresholds = np.linspace(min_thr, max_thr, n_steps)
    rows: list[dict[str, float]] = []

    for thr in thresholds:
        approved = p_arr <= thr
        n_app = int(np.sum(approved))
        if n_app == 0:
            rows.append(
                {
                    "threshold": float(thr),
                    "approved_loans": 0,
                    "approval_rate": 0.0,
                    "approved_default_rate": 0.0,
                    "total_funded_usd": 0.0,
                    "total_profit_usd": 0.0,
                    "roi_pct": 0.0,
                }
            )
            continue

        funded = float(np.sum(principals[approved]))
        profit = float(np.sum(realized[approved]))
        def_rate = float(np.mean(y_arr[approved]))
        rows.append(
            {
                "threshold": float(thr),
                "approved_loans": n_app,
                "approval_rate": float(n_app / len(y_arr)),
                "approved_default_rate": def_rate,
                "total_funded_usd": funded,
                "total_profit_usd": profit,
                "roi_pct": (100.0 * profit / funded) if funded > 0 else 0.0,
            }
        )

    sweep_df = pd.DataFrame(rows)
    best_idx = int(sweep_df["total_profit_usd"].idxmax())
    tau_star = float(sweep_df.loc[best_idx, "threshold"])
    return tau_star, sweep_df


def evaluate_business_policies(
    y_test: np.ndarray | pd.Series,
    pd_test: np.ndarray,
    cashflows_test: pd.DataFrame,
    tau_star: float,
    grade_pd_test: np.ndarray | None = None,
    grade_tau_star: float | None = None,
) -> pd.DataFrame:
    """Compare underwriting policies on the untouched Out-of-Time Test split."""
    y_arr = np.asarray(y_test, dtype=int)
    p_arr = np.asarray(pd_test, dtype=float)
    realized = realized_profit_vector(y_arr, cashflows_test)
    exp_profit = expected_profit_vector(p_arr, cashflows_test)
    principals = cashflows_test["principal"].to_numpy(dtype=float)

    policies: list[tuple[str, np.ndarray]] = [
        ("Approve All (No Model)", np.ones(len(y_arr), dtype=bool)),
        ("Naive ML Cutoff (PD <= 0.50)", p_arr <= 0.50),
        (f"Optimal Portfolio Cutoff (PD <= {tau_star:.3f})", p_arr <= tau_star),
        ("Loan-Level Positive Expected Profit (EP > 0)", exp_profit > 0.0),
    ]
    if grade_pd_test is not None and grade_tau_star is not None:
        policies.append((f"LC Grade-Only Baseline (PD <= {grade_tau_star:.3f})", grade_pd_test <= grade_tau_star))

    approve_all_profit = float(np.sum(realized))
    rows: list[dict[str, object]] = []
    for name, mask in policies:
        n_app = int(np.sum(mask))
        funded = float(np.sum(principals[mask])) if n_app > 0 else 0.0
        profit = float(np.sum(realized[mask])) if n_app > 0 else 0.0
        def_rate = float(np.mean(y_arr[mask])) if n_app > 0 else 0.0
        rows.append(
            {
                "policy": name,
                "approved_loans": n_app,
                "approval_rate": float(n_app / len(y_arr)),
                "approved_default_rate": def_rate,
                "total_funded_usd": funded,
                "total_profit_usd": profit,
                "roi_pct": (100.0 * profit / funded) if funded > 0 else 0.0,
                "profit_lift_vs_approve_all_usd": profit - approve_all_profit,
            }
        )

    return pd.DataFrame(rows)
