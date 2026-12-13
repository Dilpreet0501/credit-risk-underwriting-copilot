"""Data ingestion, origination-time leakage audit, right-censoring removal, and OOT splitting."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Strict whitelist of features available at loan origination / underwriting time.
# LendingClub internal `grade` and `sub_grade` are intentionally excluded from model features
# so the model learns directly from borrower fundamentals (and is benchmarked against a grade-only baseline).
NUMERIC_ORIGINATION_FEATURES: list[str] = [
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "emp_length",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "mths_since_last_major_derog",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
    "credit_history_months",
]

CATEGORICAL_ORIGINATION_FEATURES: list[str] = [
    "home_ownership",
    "verification_status",
    "purpose",
    "addr_state",
    "initial_list_status",
]

ORIGINATION_FEATURES: list[str] = NUMERIC_ORIGINATION_FEATURES + CATEGORICAL_ORIGINATION_FEATURES

# Explicit blacklist of post-origination / servicing columns that leak repayment outcome.
POST_ORIGINATION_LEAKAGE_COLS: set[str] = {
    "funded_amnt",
    "funded_amnt_inv",
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "pymnt_plan",
}

FORBIDDEN_MODEL_COLS: set[str] = POST_ORIGINATION_LEAKAGE_COLS | {
    "default",
    "loan_status",
    "issue_d",
    "earliest_cr_line",
    "grade",
    "sub_grade",
    "lc_grade",
    "lc_sub_grade",
    "id",
    "member_id",
}

# Raw CSV columns needed for ingestion (origination + dates + outcome/cashflow metadata).
RAW_USECOLS: list[str] = [
    "loan_amnt",
    "funded_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "loan_status",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "initial_list_status",
    "total_rec_prncp",
    "recoveries",
    "collections_12_mths_ex_med",
    "mths_since_last_major_derog",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
]


def audit_no_leakage(feature_cols: Iterable[str]) -> None:
    """Fail fast if any post-origination or target/metadata column enters the model feature matrix."""
    cols = set(feature_cols)
    bad = cols & FORBIDDEN_MODEL_COLS
    if bad:
        raise ValueError(f"Post-origination or forbidden columns detected in features: {sorted(bad)}")


def download_dataset(url: str, dest_path: Path, force: bool = False) -> Path:
    """Stream the LendingClub 2007-2014 CSV from `url` to `dest_path` if not already cached."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 10_000_000 and not force:
        return dest_path

    tmp_path = dest_path.with_suffix(".csv.part")
    req = urllib.request.Request(url, headers={"User-Agent": "credit-risk-underwriting/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp_path.replace(dest_path)
    return dest_path


def _parse_emp_length(series: pd.Series) -> pd.Series:
    """Parse LendingClub emp_length strings ('< 1 year', '10+ years', '3 years') into numeric years."""
    cleaned = (
        series.astype("string")
        .str.strip()
        .replace({"< 1 year": "0.5", "10+ years": "10"})
        .str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    )
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def _parse_term_months(series: pd.Series) -> pd.Series:
    """Parse ' 36 months' / ' 60 months' into numeric months."""
    return pd.to_numeric(series.astype("string").str.extract(r"(\d+)", expand=False), errors="coerce").astype(
        "float64"
    )


def _parse_lc_dates(series: pd.Series) -> pd.Series:
    """Parse LendingClub Mon-YY dates ('Dec-11', 'Nov-68') safely."""
    return pd.to_datetime(series, format="%b-%y", errors="coerce")


def _compute_credit_history_months(issue_d: pd.Series, earliest_cr_line: pd.Series) -> pd.Series:
    """Compute credit history length in months, fixing 2-digit year century wraparound (e.g. '68 -> 2068)."""
    ecl = earliest_cr_line.copy()
    mask_future = ecl.notna() & issue_d.notna() & (ecl > issue_d)
    if mask_future.any():
        ecl.loc[mask_future] = ecl.loc[mask_future] - pd.DateOffset(years=100)
    months = ((issue_d - ecl).dt.days / 30.4375).clip(lower=0.0)
    return months.astype("float64")


def prepare_matured_dataframe(
    raw_df: pd.DataFrame,
    good_statuses: list[str],
    bad_statuses: list[str],
) -> pd.DataFrame:
    """Clean raw LendingClub DataFrame, drop right-censored loans, and build origination features + metadata."""
    df = raw_df.copy()

    # Keep only matured outcomes to avoid right-censoring bias from active ('Current') loans
    status_map = {s: 0 for s in good_statuses}
    status_map.update({s: 1 for s in bad_statuses})
    df = df[df["loan_status"].isin(status_map)].copy()
    df["default"] = df["loan_status"].map(status_map).astype("int64")

    # Parse dates and numeric fields
    df["issue_d"] = _parse_lc_dates(df["issue_d"])
    df = df[df["issue_d"].notna()].copy()

    earliest_dt = _parse_lc_dates(df["earliest_cr_line"])
    df["credit_history_months"] = _compute_credit_history_months(df["issue_d"], earliest_dt)

    df["term"] = _parse_term_months(df["term"])
    df["emp_length"] = _parse_emp_length(df["emp_length"])
    for num_col in ("int_rate", "revol_util"):
        df[num_col] = pd.to_numeric(
            df[num_col].astype("string").str.replace("%", "", regex=False), errors="coerce"
        ).astype("float64")

    # Rename LendingClub grade columns so they remain strictly metadata
    df["lc_grade"] = df["grade"].astype("string")
    df["lc_sub_grade"] = df["sub_grade"].astype("string")

    for cat_col in CATEGORICAL_ORIGINATION_FEATURES:
        df[cat_col] = df[cat_col].astype("string").fillna("Missing")

    # Sort chronologically for reproducible Out-of-Time splitting
    df = df.sort_values("issue_d", kind="mergesort").reset_index(drop=True)

    keep_cols = ORIGINATION_FEATURES + [
        "default",
        "issue_d",
        "loan_status",
        "lc_grade",
        "lc_sub_grade",
        "funded_amnt",
        "total_rec_prncp",
        "recoveries",
    ]
    audit_no_leakage(ORIGINATION_FEATURES)
    return df[keep_cols]


def load_and_prepare_dataset(cfg: dict, paths, force_rebuild: bool = False) -> pd.DataFrame:
    """Download raw CSV if needed, prepare matured dataset, and cache as Parquet."""
    if paths.processed_data.exists() and not force_rebuild:
        return pd.read_parquet(paths.processed_data)

    raw_csv = download_dataset(cfg["data"]["url"], paths.raw_data)
    raw_df = pd.read_csv(raw_csv, usecols=RAW_USECOLS, low_memory=False)
    matured_df = prepare_matured_dataframe(
        raw_df,
        good_statuses=cfg["data"]["good_statuses"],
        bad_statuses=cfg["data"]["bad_statuses"],
    )
    matured_df.to_parquet(paths.processed_data, index=False)
    return matured_df


def chronological_oot_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically by `issue_d` snapped to whole month boundaries (zero month overlap)."""
    ordered = df.sort_values("issue_d", kind="mergesort").reset_index(drop=True)
    months = ordered["issue_d"].dt.to_period("M")
    month_counts = months.value_counts().sort_index()
    cum_frac = month_counts.cumsum() / len(ordered)

    train_end_month = cum_frac[cum_frac >= train_frac].index[0]
    val_end_month = cum_frac[cum_frac >= (train_frac + val_frac)].index[0]

    if val_end_month <= train_end_month:
        unique_months = month_counts.index.tolist()
        train_idx = unique_months.index(train_end_month)
        val_end_month = unique_months[min(train_idx + 1, len(unique_months) - 2)]

    train_df = ordered[months <= train_end_month].copy().reset_index(drop=True)
    val_df = ordered[(months > train_end_month) & (months <= val_end_month)].copy().reset_index(drop=True)
    test_df = ordered[months > val_end_month].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Empty OOT split detected: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
        )

    assert train_df["issue_d"].max() < val_df["issue_d"].min(), "Train/Val months overlap!"
    assert val_df["issue_d"].max() < test_df["issue_d"].min(), "Val/Test months overlap!"
    return train_df, val_df, test_df


def split_features_target_meta(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Separate strict origination features X, binary target y, and financial/grade metadata."""
    audit_no_leakage(ORIGINATION_FEATURES)
    X = df[ORIGINATION_FEATURES].copy()
    y = df["default"].astype("int64").copy()
    meta_cols = [
        "issue_d",
        "loan_status",
        "lc_grade",
        "lc_sub_grade",
        "loan_amnt",
        "funded_amnt",
        "term",
        "int_rate",
        "installment",
        "total_rec_prncp",
        "recoveries",
    ]
    meta = df[meta_cols].copy()
    return X, y, meta


def compute_empirical_lgd(train_meta: pd.DataFrame, y_train: pd.Series) -> float:
    """Compute empirical Loss Given Default strictly on training-set defaulted loans."""
    defaults = train_meta[y_train == 1]
    if defaults.empty:
        return 0.65
    funded = defaults["funded_amnt"].replace(0, np.nan)
    recovered = defaults["total_rec_prncp"].fillna(0.0) + defaults["recoveries"].fillna(0.0)
    loss_ratio = (1.0 - (recovered / funded)).clip(lower=0.0, upper=1.0)
    return float(loss_ratio.mean())
