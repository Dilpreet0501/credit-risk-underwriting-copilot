"""Single-applicant underwriting decision engine with calibrated PD, ECOA codes & recourse."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from credit_risk.business_metrics import compute_loan_cashflows, expected_profit_vector
from credit_risk.config import find_repo_root
from credit_risk.data import CATEGORICAL_ORIGINATION_FEATURES, NUMERIC_ORIGINATION_FEATURES
from credit_risk.explainability import (
    generate_counterfactual_recourse,
    get_ecoa_adverse_reasons,
    get_local_shap_contributions,
    unwrap_tree_pipeline,
)


def compute_monthly_installment(loan_amnt: float, int_rate: float, term: float) -> float:
    """Compute standard amortizing monthly loan payment (PMT) in USD."""
    principal = max(float(loan_amnt), 0.0)
    n_months = max(float(term), 1.0)
    monthly_rate = max(float(int_rate), 0.0) / 100.0 / 12.0
    if monthly_rate <= 0.0:
        return round(principal / n_months, 2)
    factor = (1.0 + monthly_rate) ** n_months
    return round(principal * (monthly_rate * factor) / (factor - 1.0), 2)


class UnderwritingDecisionEngine:
    """Loads calibrated model bundle and outputs underwriting decisions with ECOA explanations."""

    def __init__(self, bundle: dict[str, Any]):
        self.bundle = bundle
        self.model = bundle["model"]
        self.tau_star = float(bundle["tau_star"])
        self.lgd = float(bundle["lgd"])
        self.funding_rate = float(bundle["annual_funding_cost_rate"])
        self.band_width = float(bundle["manual_review_band_width"])
        self.feature_schema = list(bundle["feature_schema"])
        self._explainer = None

    @classmethod
    def from_artifacts(cls, artifacts_dir: str | Path | None = None) -> "UnderwritingDecisionEngine":
        art_dir = Path(artifacts_dir) if artifacts_dir else find_repo_root() / "artifacts"
        bundle = joblib.load(art_dir / "calibrated_model.joblib")
        return cls(bundle)

    def _get_explainer(self):
        if self._explainer is None:
            _, _, clf = unwrap_tree_pipeline(self.model)
            self._explainer = shap.TreeExplainer(clf)
        return self._explainer

    def _prepare_frame(self, applicant: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
        if isinstance(applicant, dict):
            df = pd.DataFrame([applicant])
        else:
            df = applicant.copy()

        for col in NUMERIC_ORIGINATION_FEATURES:
            if col not in df.columns:
                df[col] = np.nan
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

        for col in CATEGORICAL_ORIGINATION_FEATURES:
            if col not in df.columns:
                df[col] = "Missing"
            df[col] = df[col].astype("string").fillna("Missing").astype(object)

        # Auto-compute amortizing monthly installment when missing or <= 0
        missing_inst = df["installment"].isna() | (df["installment"] <= 0.0)
        can_compute = (
            missing_inst
            & df["loan_amnt"].notna()
            & (df["loan_amnt"] > 0.0)
            & df["int_rate"].notna()
            & df["term"].notna()
            & (df["term"] > 0.0)
        )
        if can_compute.any():
            for idx in df.index[can_compute]:
                df.loc[idx, "installment"] = compute_monthly_installment(
                    float(df.loc[idx, "loan_amnt"]),
                    float(df.loc[idx, "int_rate"]),
                    float(df.loc[idx, "term"]),
                )

        return df[self.feature_schema]

    def _classify_decision(self, pd_val: float) -> tuple[str, str]:
        lo = max(0.0, self.tau_star - self.band_width)
        hi = min(1.0, self.tau_star + self.band_width)
        if pd_val <= lo:
            return "APPROVE", "Low Risk"
        if pd_val <= hi:
            return "MANUAL_REVIEW", "Medium Risk"
        return "DECLINE", "High Risk"

    @staticmethod
    def _build_copilot_memo(
        pd_hat: float,
        tau_star: float,
        decision: str,
        risk_tier: str,
        exp_profit: float,
        roi_pct: float,
        ep_decision: str,
        loan_amnt: float,
        int_rate: float,
        term: float,
        installment: float,
        reasons: list[dict[str, object]],
        local_drivers: list[dict[str, object]],
        recourse: dict[str, object],
        model_name: str,
        cal_method: str,
    ) -> str:
        """Build a concise, audit-safe Credit Committee Underwriting Memo."""
        protective = [d for d in local_drivers if float(d["shap_value"]) < 0.0][:3]
        lines = [
            f"### Credit Risk Underwriting Memo ({model_name} + {cal_method} calibration)",
            f"- **Portfolio Decision:** **{decision}** ({risk_tier}) | Calibrated PD: **{pd_hat:.2%}** vs. Cutoff `tau*` **{tau_star:.2%}**",
            f"- **Unit Economics:** Requested **\\${loan_amnt:,.0f}** @ **{int_rate:.2f}%** ({int(term)}m, \\${installment:,.2f}/mo) | Expected Profit: **\\${exp_profit:+,.2f}** ({roi_pct:+.2f}% ROI) -> Loan-Level `EP > 0`: **{ep_decision}**",
        ]
        if reasons:
            reason_str = "; ".join(f"[{r['ecoa_code']}] {r['reason']}" for r in reasons)
            lines.append(f"- **Top Adverse Risk Drivers (ECOA):** {reason_str}")
        if protective:
            prot_str = "; ".join(f"`{d['feature']}` ({float(d['shap_value']):+.3f})" for d in protective)
            lines.append(f"- **Top Protective / Risk-Reducing Factors:** {prot_str}")
        if recourse.get("recourse_needed"):
            lines.append(
                f"- **Counterfactual Path:** {recourse.get('recommended_action')} "
                f"(Projected PD: **{float(recourse.get('new_pd', pd_hat)):.2%}**)"
            )
        else:
            lines.append("- **Counterfactual Path:** Applicant already qualifies under portfolio approval policy.")
        return "\n".join(lines)

    def score_applicant(self, applicant: dict[str, Any] | pd.DataFrame, top_k_reasons: int = 4) -> dict[str, Any]:
        """Score 1 loan application and return calibrated PD, decision, expected profit, ECOA codes & recourse."""
        df = self._prepare_frame(applicant)
        if len(df) != 1:
            raise ValueError("score_applicant expects a single applicant row.")

        pd_hat = float(self.model.predict_proba(df)[:, 1][0])
        decision, risk_tier = self._classify_decision(pd_hat)

        meta_df = pd.DataFrame(
            {
                "loan_amnt": df["loan_amnt"],
                "term": df["term"],
                "installment": df["installment"],
            }
        )
        cashflows = compute_loan_cashflows(meta_df, lgd=self.lgd, annual_funding_cost_rate=self.funding_rate)
        exp_profit = float(expected_profit_vector(np.array([pd_hat]), cashflows)[0])

        loan_amnt_val = float(df["loan_amnt"].iloc[0] or 0.0)
        int_rate_val = float(df["int_rate"].iloc[0] or 0.0)
        term_val = float(df["term"].iloc[0] or 36.0)
        installment_val = float(df["installment"].iloc[0] or 0.0)
        roi_pct = (exp_profit / loan_amnt_val * 100.0) if loan_amnt_val > 0.0 else 0.0
        ep_decision = "APPROVE" if exp_profit > 0.0 else "DECLINE"

        explainer = self._get_explainer()
        reasons = get_ecoa_adverse_reasons(self.model, df, top_k=top_k_reasons, explainer=explainer)
        local_drivers = get_local_shap_contributions(self.model, df, top_n=10, explainer=explainer)
        recourse = generate_counterfactual_recourse(self.model, df, approval_threshold=self.tau_star)
        memo = self._build_copilot_memo(
            pd_hat=pd_hat,
            tau_star=self.tau_star,
            decision=decision,
            risk_tier=risk_tier,
            exp_profit=exp_profit,
            roi_pct=roi_pct,
            ep_decision=ep_decision,
            loan_amnt=loan_amnt_val,
            int_rate=int_rate_val,
            term=term_val,
            installment=installment_val,
            reasons=reasons,
            local_drivers=local_drivers,
            recourse=recourse,
            model_name=self.bundle["model_name"],
            cal_method=self.bundle["calibration_method"],
        )

        return {
            "model_name": self.bundle["model_name"],
            "calibration_method": self.bundle["calibration_method"],
            "calibrated_pd": round(pd_hat, 4),
            "approval_threshold": round(self.tau_star, 4),
            "decision": decision,
            "risk_tier": risk_tier,
            "expected_profit_usd": round(exp_profit, 2),
            "expected_roi_pct": round(roi_pct, 2),
            "ep_policy_decision": ep_decision,
            "installment_used": round(installment_val, 2),
            "ecoa_adverse_reasons": reasons,
            "local_shap_drivers": local_drivers,
            "counterfactual_recourse": recourse,
            "copilot_memo": memo,
        }

    def simulate_what_if(
        self,
        base_applicant: dict[str, Any] | pd.DataFrame,
        overrides: dict[str, Any],
        top_k_reasons: int = 4,
    ) -> dict[str, Any]:
        """Compare baseline underwriting result against a modified offer/borrower what-if scenario."""
        base_df = self._prepare_frame(base_applicant)
        baseline = self.score_applicant(base_df, top_k_reasons=top_k_reasons)

        scen_df = base_df.copy()
        for col, val in overrides.items():
            if col in scen_df.columns:
                scen_df[col] = val

        # Recompute amortizing payment automatically if offer terms changed without explicit installment override
        offer_keys = {"loan_amnt", "int_rate", "term"}
        if ("installment" not in overrides) and any(k in overrides for k in offer_keys):
            scen_df["installment"] = compute_monthly_installment(
                float(scen_df["loan_amnt"].iloc[0]),
                float(scen_df["int_rate"].iloc[0]),
                float(scen_df["term"].iloc[0]),
            )

        scenario = self.score_applicant(scen_df, top_k_reasons=top_k_reasons)
        return {
            "baseline": baseline,
            "scenario": scenario,
            "delta_pd": round(scenario["calibrated_pd"] - baseline["calibrated_pd"], 4),
            "delta_expected_profit_usd": round(
                scenario["expected_profit_usd"] - baseline["expected_profit_usd"], 2
            ),
            "decision_changed": scenario["decision"] != baseline["decision"],
        }

    def score_batch(self, applicants: pd.DataFrame | list[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Vectorized batch underwriting scoring returning per-loan decisions and portfolio KPIs."""
        raw_df = pd.DataFrame(applicants) if isinstance(applicants, list) else applicants.copy()
        df = self._prepare_frame(raw_df)
        if df.empty:
            raise ValueError("Batch input contains zero rows.")

        pds = np.clip(self.model.predict_proba(df)[:, 1], 0.0, 1.0)
        decisions: list[str] = []
        tiers: list[str] = []
        for pd_val in pds:
            dec, tier = self._classify_decision(float(pd_val))
            decisions.append(dec)
            tiers.append(tier)

        meta_df = pd.DataFrame(
            {
                "loan_amnt": df["loan_amnt"],
                "term": df["term"],
                "installment": df["installment"],
            }
        )
        cashflows = compute_loan_cashflows(meta_df, lgd=self.lgd, annual_funding_cost_rate=self.funding_rate)
        exp_profits = expected_profit_vector(pds, cashflows)
        ep_decisions = np.where(exp_profits > 0.0, "APPROVE", "DECLINE")

        scored = raw_df.reset_index(drop=True).copy()
        scored["installment"] = df["installment"].to_numpy()
        scored["calibrated_pd"] = np.round(pds, 4)
        scored["decision"] = decisions
        scored["risk_tier"] = tiers
        scored["expected_profit_usd"] = np.round(exp_profits, 2)
        scored["ep_policy_decision"] = ep_decisions

        approve_mask = scored["decision"] == "APPROVE"
        review_mask = scored["decision"] == "MANUAL_REVIEW"
        decline_mask = scored["decision"] == "DECLINE"
        ep_pos_mask = scored["expected_profit_usd"] > 0.0

        summary = {
            "n_loans": int(len(scored)),
            "approved_count": int(approve_mask.sum()),
            "manual_review_count": int(review_mask.sum()),
            "declined_count": int(decline_mask.sum()),
            "approval_rate_pct": round(float(approve_mask.mean() * 100.0), 2),
            "manual_review_rate_pct": round(float(review_mask.mean() * 100.0), 2),
            "decline_rate_pct": round(float(decline_mask.mean() * 100.0), 2),
            "avg_calibrated_pd_pct": round(float(np.mean(pds) * 100.0), 2),
            "total_requested_usd": round(float(df["loan_amnt"].sum()), 2),
            "approved_funded_usd": round(float(df.loc[approve_mask, "loan_amnt"].sum()), 2),
            "approved_expected_profit_usd": round(float(exp_profits[approve_mask].sum()), 2),
            "ep_positive_loans": int(ep_pos_mask.sum()),
            "ep_positive_profit_usd": round(float(exp_profits[ep_pos_mask].sum()), 2),
        }
        return scored, summary
