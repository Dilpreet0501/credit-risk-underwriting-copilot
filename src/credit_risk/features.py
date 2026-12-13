"""Leakage-free feature engineering, winsorization, skewness transforms, and target encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler, TargetEncoder

from credit_risk.data import (
    CATEGORICAL_ORIGINATION_FEATURES,
    NUMERIC_ORIGINATION_FEATURES,
    audit_no_leakage,
)

# High-missing (>85%) columns dropped after MCAR/MAR/MNAR + OOT stability audit:
# - mths_since_last_record (90.82%): 100% redundant with pub_rec>0, 2007-2009 0.0 bug, PSI=0.63
# - mths_since_last_major_derog (86.93%): 100% missing pre-2012 (MAR), signal vanishes in 2014 OOT
DROPPED_HIGH_MISSING_FEATURES: list[str] = [
    "mths_since_last_record",
    "mths_since_last_major_derog",
]
# Structural MNAR column replaced cleanly by `mths_since_last_delinq_missing` + `delinq_recency_risk`
RAW_REPLACED_BY_RECENCY_FEATURES: list[str] = ["mths_since_last_delinq"]
# Dead-weight near-constant raw indicators pruned via Validation SHAP + LR ablation (>99.5% zeros)
DROPPED_LOW_SIGNAL_RAW_FEATURES: list[str] = [
    "collections_12_mths_ex_med",
    "acc_now_delinq",
]

MODEL_RAW_NUMERIC_FEATURES: list[str] = [
    c
    for c in NUMERIC_ORIGINATION_FEATURES
    if c
    not in DROPPED_HIGH_MISSING_FEATURES
    + RAW_REPLACED_BY_RECENCY_FEATURES
    + DROPPED_LOW_SIGNAL_RAW_FEATURES
]

# Predictable MAR bureau balance columns (39.09% pre-Aug-2012 missing, 0% OOT Test)
MAR_ITER_IMPUTE_FEATURES: list[str] = ["tot_cur_bal", "total_rev_hi_lim"]
ITER_IMPUTE_NUMERIC_PREDICTORS: list[str] = [
    "annual_inc",
    "revol_bal",
    "revol_util",
    "loan_amnt",
    "int_rate",
    "installment",
    "dti",
    "open_acc",
    "total_acc",
    "credit_history_months",
]
MEDIAN_IMPUTE_RAW_FEATURES: list[str] = [
    c for c in MODEL_RAW_NUMERIC_FEATURES if c not in MAR_ITER_IMPUTE_FEATURES
]

ENGINEERED_DERIVED_NUMERIC_FEATURES: list[str] = [
    # Original affordability & missingness features
    "loan_to_income",
    "payment_to_income",
    "revol_bal_to_income",
    "credit_limit_utilization",
    "open_to_total_acc_ratio",
    "mths_since_last_delinq_missing",
    "emp_length_missing",
    "tot_cur_bal_missing",
    # EDA-driven cashflow, interaction, account depth & recency features
    "post_loan_dti",
    "monthly_free_cashflow",
    "total_interest_cost",
    "interest_to_income",
    "int_rate_x_term",
    "dti_x_revol_util",
    "closed_acc",
    "avg_cur_bal_per_acc",
    "avg_revol_bal_per_acc",
    "inq_per_credit_year",
    "credit_line_growth_rate",
    "delinq_recency_risk",
]

ALL_MODEL_NUMERIC_FEATURES: list[str] = MODEL_RAW_NUMERIC_FEATURES + ENGINEERED_DERIVED_NUMERIC_FEATURES
ALL_MODEL_CATEGORICAL_FEATURES: list[str] = list(CATEGORICAL_ORIGINATION_FEATURES)

# 1. Heavily right-skewed truly continuous features (|raw_skew| > 0.5 AND |winsor_skew| > 1.0 -> Winsorized + Yeo-Johnson)
SKEWED_CONTINUOUS_FEATURES: list[str] = [
    # Raw (5) — excludes discrete inq_last_6mths & 94.5%-zero tot_coll_amt
    "revol_bal",
    "total_rev_hi_lim",
    "annual_inc",
    "tot_cur_bal",
    "credit_history_months",
    # Engineered (9)
    "avg_revol_bal_per_acc",
    "inq_per_credit_year",
    "monthly_free_cashflow",
    "total_interest_cost",
    "interest_to_income",
    "avg_cur_bal_per_acc",
    "revol_bal_to_income",
    "credit_line_growth_rate",
    "int_rate_x_term",
]

# 2. Moderately skewed, discrete count, or zero-inflated features -> Winsorized ONLY (no Yeo-Johnson)
WINSORIZE_ONLY_FEATURES: list[str] = [
    # Raw (6)
    "tot_coll_amt",
    "inq_last_6mths",
    "installment",
    "loan_amnt",
    "open_acc",
    "total_acc",
    # Engineered (4)
    "loan_to_income",
    "payment_to_income",
    "dti_x_revol_util",
    "closed_acc",
]

# 3. Excluded from BOTH winsorization and power transform:
#    (a) Already symmetric continuous (-0.5 <= raw_skew <= 0.5, 7 cols)
#    (b) Sparse counts, missingness flags & bounded recency risk (7 cols)
NO_WINSOR_NO_TRANSFORM_NUMERIC_FEATURES: list[str] = [
    # Symmetric continuous (-0.5 <= raw_skew <= 0.5)
    "int_rate",
    "emp_length",
    "dti",
    "revol_util",
    "credit_limit_utilization",
    "open_to_total_acc_ratio",
    "post_loan_dti",
    # Sparse counts, missingness flags & recency risk
    "term",
    "delinq_2yrs",
    "pub_rec",
    "mths_since_last_delinq_missing",
    "emp_length_missing",
    "tot_cur_bal_missing",
    "delinq_recency_risk",
]

CONTINUOUS_WINSORIZE_FEATURES: list[str] = SKEWED_CONTINUOUS_FEATURES + WINSORIZE_ONLY_FEATURES

TARGET_ENCODED_CATEGORICALS: list[str] = ["addr_state", "purpose"]
ONEHOT_CATEGORICALS: list[str] = ["home_ownership", "verification_status", "initial_list_status", "purpose"]


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leakage-free missing-value cleaning, IterativeImputer (MAR cols), and domain feature engineering.

    Matches the EDA workflow strictly inside training folds:
    1. Drops >85% noisy/redundant columns (`mths_since_last_record`, `mths_since_last_major_derog`).
    2. Fixes 2007-2009 `0.0` placeholder bug on `mths_since_last_delinq` (where `delinq_2yrs == 0`)
       and converts it to `mths_since_last_delinq_missing` + `delinq_recency_risk` (`0.0` when NaN).
    3. Captures `emp_length_missing` and `tot_cur_bal_missing`, median-imputes `<5%` columns and
       zero-inflated `tot_coll_amt`, and imputes `tot_cur_bal` & `total_rev_hi_lim` via `IterativeImputer`
       using correlated borrower financials + `is_mortgage`.
    4. Computes origination credit ratios, interactions, and balance depth features on the clean values.
    """

    def _build_iter_matrix(
        self,
        df: pd.DataFrame,
        medians: dict[str, float],
        mar_cols: list[str],
    ) -> np.ndarray:
        """Assemble clean float64 NumPy array for IterativeImputer (active MAR cols + predictors + is_mortgage)."""
        cols: list[np.ndarray] = []
        for col in mar_cols:
            vals = (
                pd.to_numeric(df[col], errors="coerce").to_numpy(dtype="float64")
                if col in df.columns
                else np.full(len(df), np.nan, dtype="float64")
            )
            cols.append(vals)
        for col in ITER_IMPUTE_NUMERIC_PREDICTORS:
            vals = (
                pd.to_numeric(df[col], errors="coerce").to_numpy(dtype="float64")
                if col in df.columns
                else np.full(len(df), np.nan, dtype="float64")
            )
            fill_val = medians.get(col, 0.0)
            vals = np.where(np.isnan(vals), fill_val, vals)
            cols.append(vals)
        if "home_ownership" in df.columns:
            is_mortgage = (df["home_ownership"].astype("string") == "MORTGAGE").to_numpy(dtype="float64")
        else:
            is_mortgage = np.zeros(len(df), dtype="float64")
        cols.append(is_mortgage)
        return np.column_stack(cols)

    def fit(self, X: pd.DataFrame, y=None):
        audit_no_leakage(X.columns)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)

        medians: dict[str, float] = {}
        for col in MEDIAN_IMPUTE_RAW_FEATURES:
            if col in X.columns:
                med = pd.to_numeric(X[col], errors="coerce").median()
                medians[col] = 0.0 if pd.isna(med) else float(med)
            else:
                medians[col] = 0.0
        self.raw_medians_ = medians

        # Only include MAR columns that actually have >=1 observed value in the training fold
        # (early expanding TimeSeriesSplit CV folds pre-2012 have 100% NaN in both columns)
        self.active_mar_cols_: list[str] = [
            col
            for col in MAR_ITER_IMPUTE_FEATURES
            if col in X.columns and pd.to_numeric(X[col], errors="coerce").notna().any()
        ]
        if self.active_mar_cols_:
            iter_matrix = self._build_iter_matrix(X, self.raw_medians_, self.active_mar_cols_)
            self.mar_imputer_ = IterativeImputer(
                estimator=Ridge(alpha=10.0),
                max_iter=10,
                min_value=0.0,
                random_state=42,
            )
            self.mar_imputer_.fit(iter_matrix)
        else:
            self.mar_imputer_ = None
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        audit_no_leakage(df.columns)

        # Capture informative missingness & structural recency BEFORE any numeric imputation
        delinq_raw = pd.to_numeric(df["delinq_2yrs"], errors="coerce")
        if "mths_since_last_delinq" in df.columns:
            mths_delinq = pd.to_numeric(df["mths_since_last_delinq"], errors="coerce")
            bad_delinq_mask = (delinq_raw == 0.0) & (mths_delinq == 0.0)
            mths_delinq = mths_delinq.mask(bad_delinq_mask, np.nan)
            df["mths_since_last_delinq_missing"] = mths_delinq.isna().astype("float64")
            df["delinq_recency_risk"] = (1.0 / (mths_delinq.clip(lower=0.0) + 1.0)).fillna(0.0)
        else:
            df["mths_since_last_delinq_missing"] = 1.0
            df["delinq_recency_risk"] = 0.0

        df["emp_length_missing"] = pd.to_numeric(df["emp_length"], errors="coerce").isna().astype("float64")
        df["tot_cur_bal_missing"] = pd.to_numeric(df["tot_cur_bal"], errors="coerce").isna().astype("float64")

        # Impute <5% missing columns + zero-inflated tot_coll_amt with training medians
        for col in MEDIAN_IMPUTE_RAW_FEATURES:
            series = pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)
            df[col] = series.fillna(self.raw_medians_[col])

        # Impute predictable 39.09% MAR columns (tot_cur_bal & total_rev_hi_lim) with training-fit IterativeImputer
        if self.mar_imputer_ is not None and self.active_mar_cols_:
            iter_matrix = self._build_iter_matrix(df, self.raw_medians_, self.active_mar_cols_)
            imputed_block = self.mar_imputer_.transform(iter_matrix)
            for i, col in enumerate(self.active_mar_cols_):
                df[col] = np.clip(imputed_block[:, i], 0.0, None)
        for col in MAR_ITER_IMPUTE_FEATURES:
            if col not in self.active_mar_cols_:
                series = pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)
                df[col] = series.fillna(0.0)

        annual_inc_safe = df["annual_inc"].clip(lower=0.0)
        loan_amnt = df["loan_amnt"]
        term = df["term"].clip(lower=1.0)
        int_rate = df["int_rate"]
        installment = df["installment"]
        revol_bal = df["revol_bal"]
        revol_util = df["revol_util"]
        total_rev_hi_lim = df["total_rev_hi_lim"].clip(lower=0.0)
        tot_cur_bal = df["tot_cur_bal"]
        open_acc = df["open_acc"]
        total_acc = df["total_acc"].clip(lower=0.0)
        delinq = df["delinq_2yrs"]
        pub_rec = df["pub_rec"]
        dti = df["dti"]
        inq_6m = df["inq_last_6mths"]
        credit_hist_m = df["credit_history_months"].clip(lower=0.0)

        df["credit_history_months"] = credit_hist_m
        df["loan_to_income"] = loan_amnt / (annual_inc_safe + 1.0)
        df["payment_to_income"] = installment / ((annual_inc_safe / 12.0) + 1.0)
        df["revol_bal_to_income"] = revol_bal / (annual_inc_safe + 1.0)
        df["credit_limit_utilization"] = revol_bal / (total_rev_hi_lim + 1.0)
        df["open_to_total_acc_ratio"] = open_acc / (total_acc + 1.0)

        # EDA-driven financial stress, balance depth & inquiry velocity features (computed on clean imputed values)
        df["post_loan_dti"] = (dti / 100.0) + df["payment_to_income"]
        df["monthly_free_cashflow"] = (annual_inc_safe / 12.0) * (
            1.0 - (dti.clip(lower=0.0, upper=100.0) / 100.0)
        ) - installment
        df["total_interest_cost"] = ((installment * term) - loan_amnt).clip(lower=0.0)
        df["interest_to_income"] = df["total_interest_cost"] / (annual_inc_safe + 1.0)
        df["int_rate_x_term"] = int_rate * (term / 12.0)
        df["dti_x_revol_util"] = dti * revol_util
        df["closed_acc"] = (total_acc - open_acc).clip(lower=0.0)
        df["avg_cur_bal_per_acc"] = tot_cur_bal / (open_acc.clip(lower=0.0) + 1.0)
        df["avg_revol_bal_per_acc"] = revol_bal / (open_acc.clip(lower=0.0) + 1.0)
        credit_years = (credit_hist_m / 12.0) + 0.5
        df["inq_per_credit_year"] = inq_6m / credit_years
        df["credit_line_growth_rate"] = open_acc / credit_years

        for col in ALL_MODEL_NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

        for col in ALL_MODEL_CATEGORICAL_FEATURES:
            df[col] = df[col].astype("string").fillna("Missing").astype(object)

        return df[ALL_MODEL_NUMERIC_FEATURES + ALL_MODEL_CATEGORICAL_FEATURES]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(ALL_MODEL_NUMERIC_FEATURES + ALL_MODEL_CATEGORICAL_FEATURES, dtype=object)


class QuantileWinsorizer(BaseEstimator, TransformerMixin):
    """Clip extreme numeric outliers using quantiles fit strictly on the training fold."""

    def __init__(self, lower_quantile: float = 0.005, upper_quantile: float = 0.995):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype="float64")
        self.n_features_in_ = arr.shape[1]
        self.lower_bounds_ = np.nanquantile(arr, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_quantile, axis=0)
        self.lower_bounds_ = np.where(np.isnan(self.lower_bounds_), -np.inf, self.lower_bounds_)
        self.upper_bounds_ = np.where(np.isnan(self.upper_bounds_), np.inf, self.upper_bounds_)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype="float64")
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class SkewnessTransformer(BaseEstimator, TransformerMixin):
    """Apply Yeo-Johnson power transform (fit strictly on training fold) to reduce skewness."""

    def __init__(self):
        pass

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype="float64")
        self.n_features_in_ = arr.shape[1]
        self.pt_ = PowerTransformer(method="yeo-johnson", standardize=False)
        self.pt_.fit(arr)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype="float64")
        return self.pt_.transform(arr)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"skew{i}" for i in range(self.n_features_in_)], dtype=object)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Group rare or unseen categorical levels into `other_label` using training frequencies only."""

    def __init__(self, min_freq: float = 0.01, other_label: str = "OTHER_RARE"):
        self.min_freq = min_freq
        self.other_label = other_label

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=object)
        self.n_features_in_ = arr.shape[1]
        self.frequent_categories_: list[set[str]] = []
        n_rows = max(len(arr), 1)
        for col_idx in range(self.n_features_in_):
            s = pd.Series(arr[:, col_idx]).astype(str)
            freqs = s.value_counts(dropna=False) / n_rows
            keep = set(freqs[freqs >= self.min_freq].index.tolist())
            self.frequent_categories_.append(keep)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=object).copy()
        for col_idx in range(self.n_features_in_):
            keep = self.frequent_categories_[col_idx]
            col_vals = arr[:, col_idx]
            arr[:, col_idx] = [str(v) if str(v) in keep else self.other_label for v in col_vals]
        return arr

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"cat{i}" for i in range(self.n_features_in_)], dtype=object)


class NamedTargetEncoder(BaseEstimator, TransformerMixin):
    """Leakage-free cross-fitted TargetEncoder with explicit `<col>_te` output names."""

    def __init__(self, cv: int = 5, random_state: int = 42):
        self.cv = cv
        self.random_state = random_state

    def _make_encoder(self) -> TargetEncoder:
        return TargetEncoder(
            target_type="binary",
            smooth="auto",
            cv=self.cv,
            random_state=self.random_state,
        )

    def fit(self, X, y):
        self.encoder_ = self._make_encoder()
        self.encoder_.fit(X, y)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def fit_transform(self, X, y=None):
        self.encoder_ = self._make_encoder()
        self.n_features_in_ = np.asarray(X).shape[1]
        return self.encoder_.fit_transform(X, y)

    def transform(self, X):
        return self.encoder_.transform(X)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray([f"{c}_te" for c in input_features], dtype=object)
        return np.asarray([f"te{i}_te" for i in range(self.n_features_in_)], dtype=object)


def build_preprocessor(scale_numeric: bool = False, transform_skewed: bool = True) -> ColumnTransformer:
    """Build leakage-free ColumnTransformer with targeted winsorization, skewness transform, and TargetEncoder."""
    transformers = []

    if transform_skewed:
        skew_steps = [
            ("winsorizer", QuantileWinsorizer(lower_quantile=0.005, upper_quantile=0.995)),
            ("imputer", SimpleImputer(strategy="median")),
            ("power", SkewnessTransformer()),
        ]
        other_steps = [
            ("winsorizer", QuantileWinsorizer(lower_quantile=0.005, upper_quantile=0.995)),
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if scale_numeric:
            skew_steps.append(("scaler", StandardScaler()))
            other_steps.append(("scaler", StandardScaler()))
        transformers.append(("skewed_num", Pipeline(steps=skew_steps), SKEWED_CONTINUOUS_FEATURES))
        transformers.append(("winsor_only_num", Pipeline(steps=other_steps), WINSORIZE_ONLY_FEATURES))
    else:
        cont_steps = [
            ("winsorizer", QuantileWinsorizer(lower_quantile=0.005, upper_quantile=0.995)),
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if scale_numeric:
            cont_steps.append(("scaler", StandardScaler()))
        transformers.append(("cont_num", Pipeline(steps=cont_steps), CONTINUOUS_WINSORIZE_FEATURES))

    no_tx_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        no_tx_steps.append(("scaler", StandardScaler()))
    transformers.append(("no_winsor_no_tx_num", Pipeline(steps=no_tx_steps), NO_WINSOR_NO_TRANSFORM_NUMERIC_FEATURES))

    te_steps = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("target_enc", NamedTargetEncoder(cv=5, random_state=42)),
    ]
    if scale_numeric:
        te_steps.append(("scaler", StandardScaler()))
    transformers.append(("target_enc", Pipeline(steps=te_steps), TARGET_ENCODED_CATEGORICALS))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("rare_grouper", RareCategoryGrouper(min_freq=0.01, other_label="OTHER_RARE")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers.append(("cat", cat_pipeline, ONEHOT_CATEGORICALS))

    return ColumnTransformer(
        transformers=transformers,
        verbose_feature_names_out=False,
    )
