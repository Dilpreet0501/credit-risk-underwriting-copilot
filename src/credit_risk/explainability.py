"""SHAP explainability, ECOA Adverse Action Reason Codes, and counterfactual recourse."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap

# Map engineered / raw feature names to standardized ECOA Adverse Action Reason categories
ECOA_REASON_CATALOG: dict[str, tuple[str, str]] = {
    "int_rate": ("AA01", "Elevated interest rate / risk pricing tier"),
    "term": ("AA02", "Extended loan repayment term (60 months)"),
    "dti": ("AA03", "High debt-to-income (DTI) ratio"),
    "high_dti_flag": ("AA03", "High debt-to-income (DTI) ratio"),
    "payment_to_income": ("AA04", "High monthly installment relative to gross income"),
    "loan_to_income": ("AA05", "Requested loan amount high relative to annual income"),
    "loan_amnt": ("AA05", "Requested loan amount high relative to annual income"),
    "installment": ("AA04", "High monthly installment relative to gross income"),
    "annual_inc": ("AA06", "Insufficient verified annual income for requested loan"),
    "revol_util": ("AA07", "High proportion of revolving credit limits utilized"),
    "credit_limit_utilization": ("AA07", "High proportion of revolving credit limits utilized"),
    "revol_bal": ("AA08", "Elevated revolving credit balances"),
    "revol_bal_to_income": ("AA08", "Elevated revolving credit balances relative to income"),
    "delinq_2yrs": ("AA09", "Recent delinquency on credit obligations"),
    "any_delinq_flag": ("AA09", "Recent delinquency on credit obligations"),
    "mths_since_last_delinq": ("AA09", "Recent delinquency on credit obligations"),
    "mths_since_last_delinq_missing": ("AA09", "Delinquency history status"),
    "pub_rec": ("AA10", "Derogatory public record or collection history"),
    "any_pubrec_flag": ("AA10", "Derogatory public record or collection history"),
    "derog_delinq_interaction": ("AA10", "Combined delinquency and derogatory record severity"),
    "mths_since_last_record": ("AA10", "Derogatory public record or collection history"),
    "mths_since_last_major_derog": ("AA10", "Major derogatory credit history"),
    "tot_coll_amt": ("AA10", "Outstanding collection amounts reported"),
    "collections_12_mths_ex_med": ("AA10", "Recent non-medical collections"),
    "acc_now_delinq": ("AA09", "Currently delinquent credit accounts"),
    "inq_last_6mths": ("AA11", "Excessive recent credit inquiries"),
    "credit_history_months": ("AA12", "Insufficient length of established credit history"),
    "open_acc": ("AA13", "Number of open credit accounts"),
    "total_acc": ("AA13", "Limited or imbalanced total credit trade lines"),
    "open_to_total_acc_ratio": ("AA13", "High ratio of active to total credit accounts"),
    "emp_length": ("AA14", "Limited length of employment at current job"),
    "emp_length_missing": ("AA14", "Unreported or unverified employment tenure"),
    "tot_cur_bal": ("AA15", "Total current debt obligations across accounts"),
    "total_rev_hi_lim": ("AA07", "Limited total revolving credit line capacity"),
    "post_loan_dti": ("AA03", "Projected post-loan debt-to-income burden"),
    "monthly_free_cashflow": ("AA06", "Insufficient remaining monthly disposable income after debt"),
    "total_interest_cost": ("AA01", "High cumulative interest obligation over loan term"),
    "interest_to_income": ("AA04", "Cumulative interest cost high relative to annual income"),
    "int_rate_x_term": ("AA01", "Combined interest rate and extended repayment duration"),
    "dti_x_revol_util": ("AA07", "Combined debt-to-income and revolving utilization stress"),
    "closed_acc": ("AA13", "Limited history of satisfactorily closed credit accounts"),
    "avg_cur_bal_per_acc": ("AA15", "High average debt balance per open credit account"),
    "avg_revol_bal_per_acc": ("AA08", "High average revolving balance per open credit account"),
    "inq_per_credit_year": ("AA11", "High rate of credit inquiries relative to credit history age"),
    "credit_line_growth_rate": ("AA13", "Rapid accumulation of open credit accounts"),
    "delinq_recency_risk": ("AA09", "Recent delinquency activity on credit bureau file"),
    "derog_recency_risk": ("AA10", "Recent major derogatory event on credit bureau file"),
    "record_recency_risk": ("AA10", "Recent public record event on credit bureau file"),
    "addr_state_te": ("AA19", "Regional macroeconomic risk factor"),
    "purpose_te": ("AA16", "Loan purpose historical default risk profile"),
}


def map_feature_to_ecoa_reason(feature_name: str) -> tuple[str, str]:
    """Map raw, engineered, or one-hot feature name to an ECOA code and human-readable reason."""
    if feature_name in ECOA_REASON_CATALOG:
        return ECOA_REASON_CATALOG[feature_name]
    if feature_name.startswith("purpose_"):
        purpose = feature_name.replace("purpose_", "")
        return ("AA16", f"Loan purpose risk profile ({purpose})")
    if feature_name.startswith("home_ownership_"):
        ho = feature_name.replace("home_ownership_", "")
        return ("AA17", f"Housing / collateral status ({ho})")
    if feature_name.startswith("verification_status_"):
        return ("AA18", "Income verification status")
    if feature_name.startswith("addr_state_"):
        return ("AA19", "Regional macroeconomic risk factor")
    if feature_name.startswith("initial_list_status_"):
        return ("AA20", "Loan listing / funding channel attribute")
    return ("AA99", f"Credit profile factor ({feature_name})")


def unwrap_tree_pipeline(model):
    """Extract (feature_engineer, preprocessor, tree_classifier) from Pipeline, VotingClassifier, or CalibratedClassifierCV."""
    base = model
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        cal_est = model.calibrated_classifiers_[0]
        base = getattr(cal_est, "estimator", getattr(cal_est, "base_estimator", model))
        if hasattr(base, "estimator"):
            base = base.estimator

    # If VotingClassifier ensemble won, unwrap its primary tree estimator (xgboost or lightgbm)
    if hasattr(base, "named_estimators_"):
        for preferred in ("xgboost", "lightgbm", "hist_gradient_boosting"):
            if preferred in base.named_estimators_:
                base = base.named_estimators_[preferred]
                break

    if not hasattr(base, "named_steps"):
        raise ValueError("Model does not expose named_steps; cannot unwrap tree pipeline for SHAP.")

    return (
        base.named_steps["feature_engineer"],
        base.named_steps["preprocessor"],
        base.named_steps["classifier"],
    )


def _extract_positive_class_shap(shap_vals) -> np.ndarray:
    """Normalize SHAP output across tree libraries (list, 3D array, or 2D array) into (n_samples, n_features)."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[-1], dtype=float)
    else:
        arr = np.asarray(shap_vals, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
    return arr


def transform_for_shap(model, X_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], object]:
    """Run raw origination DataFrame through feature_engineer + preprocessor for TreeExplainer."""
    fe, prep, clf = unwrap_tree_pipeline(model)
    X_eng = fe.transform(X_df)
    X_proc = prep.transform(X_eng)
    feature_names = [str(f) for f in prep.get_feature_names_out()]
    X_proc_df = pd.DataFrame(X_proc, columns=feature_names, index=X_df.index)
    return X_proc_df, feature_names, clf


def compute_global_shap(
    model,
    X_df: pd.DataFrame,
    max_samples: int = 2000,
    random_state: int = 42,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Compute global SHAP values on a sample and return (shap_values, X_proc_df, importance_df)."""
    if len(X_df) > max_samples:
        sample_df = X_df.sample(n=max_samples, random_state=random_state)
    else:
        sample_df = X_df

    X_proc_df, feature_names, clf = transform_for_shap(model, sample_df)
    explainer = shap.TreeExplainer(clf)
    shap_values = _extract_positive_class_shap(explainer.shap_values(X_proc_df))

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    importance_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return shap_values, X_proc_df, importance_df


def get_ecoa_adverse_reasons(
    model,
    applicant_df: pd.DataFrame,
    top_k: int = 4,
    explainer=None,
) -> list[dict[str, object]]:
    """Return top `top_k` ECOA Adverse Action Reason Codes driving higher default risk for 1 applicant."""
    if len(applicant_df) != 1:
        raise ValueError("applicant_df must contain exactly 1 row.")

    X_proc_df, feature_names, clf = transform_for_shap(model, applicant_df)
    exp = explainer or shap.TreeExplainer(clf)
    shap_row = _extract_positive_class_shap(exp.shap_values(X_proc_df))[0]

    # Aggregate positive SHAP contributions (pushing toward default) by ECOA code
    reason_scores: dict[str, dict[str, object]] = {}
    for fname, sval, fval in zip(feature_names, shap_row, X_proc_df.iloc[0].to_numpy()):
        if sval <= 0:
            continue
        code, desc = map_feature_to_ecoa_reason(fname)
        entry = reason_scores.setdefault(
            code,
            {
                "ecoa_code": code,
                "reason": desc,
                "shap_impact": 0.0,
                "top_feature": fname,
                "top_feature_shap": -1.0,
                "feature_value": float(fval),
            },
        )
        entry["shap_impact"] = float(entry["shap_impact"]) + float(sval)
        if sval > float(entry["top_feature_shap"]):
            entry["top_feature"] = fname
            entry["top_feature_shap"] = float(sval)
            entry["feature_value"] = float(fval)

    ranked = sorted(reason_scores.values(), key=lambda x: float(x["shap_impact"]), reverse=True)
    for item in ranked:
        item.pop("top_feature_shap", None)
    return ranked[:top_k]


def get_local_shap_contributions(
    model,
    applicant_df: pd.DataFrame,
    top_n: int = 10,
    explainer=None,
) -> list[dict[str, object]]:
    """Return top `top_n` local signed SHAP drivers sorted by |shap_value| descending."""
    if len(applicant_df) != 1:
        raise ValueError("applicant_df must contain exactly 1 row.")

    X_proc_df, feature_names, clf = transform_for_shap(model, applicant_df)
    exp = explainer or shap.TreeExplainer(clf)
    shap_row = _extract_positive_class_shap(exp.shap_values(X_proc_df))[0]

    contributions = []
    for fname, sval, fval in zip(feature_names, shap_row, X_proc_df.iloc[0].to_numpy()):
        code, desc = map_feature_to_ecoa_reason(fname)
        contributions.append(
            {
                "feature": fname,
                "ecoa_code": code,
                "reason": desc,
                "feature_value": round(float(fval), 4),
                "shap_value": round(float(sval), 4),
                "direction": "increases_risk" if float(sval) >= 0.0 else "reduces_risk",
            }
        )

    contributions.sort(key=lambda item: abs(float(item["shap_value"])), reverse=True)
    return contributions[:top_n]


def generate_counterfactual_recourse(
    model,
    applicant_df: pd.DataFrame,
    approval_threshold: float,
) -> dict[str, object]:
    """Search simple, actionable borrower/offer adjustments that lower calibrated PD below `approval_threshold`."""
    base_pd = float(model.predict_proba(applicant_df)[:, 1][0])
    if base_pd <= approval_threshold:
        return {
            "recourse_needed": False,
            "current_pd": base_pd,
            "target_pd": approval_threshold,
            "recommended_action": "Applicant already meets approval cutoff.",
            "new_pd": base_pd,
        }

    row = applicant_df.iloc[0]
    candidates: list[tuple[str, dict[str, float]]] = []

    loan_amnt = float(row.get("loan_amnt", 0.0) or 0.0)
    int_rate = float(row.get("int_rate", 12.0) or 12.0)
    installment = float(row.get("installment", 0.0) or 0.0)
    term = float(row.get("term", 36.0) or 36.0)
    dti = float(row.get("dti", 0.0) or 0.0)
    revol_util = float(row.get("revol_util", 0.0) or 0.0)

    def _pmt(principal: float, annual_rate_pct: float, months: float) -> float:
        n = max(float(months), 1.0)
        r = max(float(annual_rate_pct), 0.0) / 100.0 / 12.0
        if r <= 0.0:
            return principal / n
        factor = (1.0 + r) ** n
        return principal * (r * factor) / (factor - 1.0)

    if loan_amnt > 2000:
        candidates.append(
            (
                "Reduce requested loan amount by 20%",
                {"loan_amnt": loan_amnt * 0.80, "installment": installment * 0.80},
            )
        )
        candidates.append(
            (
                "Reduce requested loan amount by 35%",
                {"loan_amnt": loan_amnt * 0.65, "installment": installment * 0.65},
            )
        )
    if term > 36:
        candidates.append(
            (
                "Shorten loan term to 36 months",
                {"term": 36.0, "installment": _pmt(loan_amnt, int_rate, 36.0)},
            )
        )
    if dti > 15:
        candidates.append(("Lower DTI by 8 percentage points (pay down monthly debt)", {"dti": max(dti - 8.0, 0.0)}))
    if revol_util > 30:
        candidates.append(
            ("Reduce revolving credit utilization to 25%", {"revol_util": min(revol_util, 25.0)})
        )
    if loan_amnt > 2000 and dti > 15:
        candidates.append(
            (
                "Reduce loan amount by 25% AND lower DTI by 8 percentage points",
                {
                    "loan_amnt": loan_amnt * 0.75,
                    "installment": installment * 0.75,
                    "dti": max(dti - 8.0, 0.0),
                },
            )
        )

    best_action = None
    best_pd = base_pd

    for label, edits in candidates:
        mod = applicant_df.copy()
        for col, val in edits.items():
            if col in mod.columns:
                mod[col] = val
        new_pd = float(model.predict_proba(mod)[:, 1][0])
        if new_pd <= approval_threshold:
            return {
                "recourse_needed": True,
                "achieved_approval": True,
                "current_pd": base_pd,
                "target_pd": approval_threshold,
                "recommended_action": label,
                "new_pd": new_pd,
            }
        if new_pd < best_pd:
            best_pd = new_pd
            best_action = label

    return {
        "recourse_needed": True,
        "achieved_approval": False,
        "current_pd": base_pd,
        "target_pd": approval_threshold,
        "recommended_action": best_action or "No single offer adjustment brought PD below cutoff.",
        "new_pd": best_pd,
    }
