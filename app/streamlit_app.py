"""Interactive Streamlit Credit Risk Underwriting & Explainability Copilot."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from credit_risk.data import ORIGINATION_FEATURES  # noqa: E402
from credit_risk.predict import UnderwritingDecisionEngine, compute_monthly_installment  # noqa: E402

st.set_page_config(
    page_title="Credit Risk Underwriting & Explainability Copilot",
    page_icon="🏦",
    layout="wide",
)

PRESET_APPLICANTS: dict[str, dict[str, Any]] = {
    "Prime Low-Risk Borrower": {
        "loan_amnt": 12000.0,
        "term": 36,
        "int_rate": 7.90,
        "annual_inc": 98000.0,
        "dti": 10.5,
        "emp_length": 8.0,
        "emp_missing": False,
        "home_ownership": "MORTGAGE",
        "verification_status": "Verified",
        "purpose": "debt_consolidation",
        "addr_state": "CO",
        "initial_list_status": "w",
        "credit_history_months": 216.0,
        "revol_bal": 9500.0,
        "total_rev_hi_lim": 45000.0,
        "revol_util": 21.1,
        "tot_cur_bal": 215000.0,
        "tot_coll_amt": 0.0,
        "open_acc": 10.0,
        "total_acc": 26.0,
        "inq_last_6mths": 0.0,
        "delinq_2yrs": 0.0,
        "pub_rec": 0.0,
        "never_delinq": True,
        "mths_since_last_delinq": 48.0,
    },
    "Borderline Manual Review": {
        "loan_amnt": 20000.0,
        "term": 60,
        "int_rate": 16.99,
        "annual_inc": 58000.0,
        "dti": 22.8,
        "emp_length": 4.0,
        "emp_missing": False,
        "home_ownership": "RENT",
        "verification_status": "Source Verified",
        "purpose": "debt_consolidation",
        "addr_state": "FL",
        "initial_list_status": "f",
        "credit_history_months": 132.0,
        "revol_bal": 18200.0,
        "total_rev_hi_lim": 25000.0,
        "revol_util": 72.8,
        "tot_cur_bal": 38000.0,
        "tot_coll_amt": 0.0,
        "open_acc": 12.0,
        "total_acc": 21.0,
        "inq_last_6mths": 2.0,
        "delinq_2yrs": 0.0,
        "pub_rec": 0.0,
        "never_delinq": True,
        "mths_since_last_delinq": 36.0,
    },
    "High-Risk Decline": {
        "loan_amnt": 28000.0,
        "term": 60,
        "int_rate": 23.99,
        "annual_inc": 36000.0,
        "dti": 31.5,
        "emp_length": 1.0,
        "emp_missing": True,
        "home_ownership": "RENT",
        "verification_status": "Not Verified",
        "purpose": "small_business",
        "addr_state": "NV",
        "initial_list_status": "f",
        "credit_history_months": 66.0,
        "revol_bal": 21500.0,
        "total_rev_hi_lim": 23000.0,
        "revol_util": 93.5,
        "tot_cur_bal": 29000.0,
        "tot_coll_amt": 850.0,
        "open_acc": 15.0,
        "total_acc": 19.0,
        "inq_last_6mths": 5.0,
        "delinq_2yrs": 2.0,
        "pub_rec": 1.0,
        "never_delinq": False,
        "mths_since_last_delinq": 6.0,
    },
}

HOME_OPTIONS = ["MORTGAGE", "RENT", "OWN", "OTHER"]
VERIF_OPTIONS = ["Not Verified", "Source Verified", "Verified"]
PURPOSE_OPTIONS = [
    "debt_consolidation",
    "credit_card",
    "home_improvement",
    "major_purchase",
    "small_business",
    "car",
    "medical",
    "moving",
    "wedding",
    "other",
]
STATE_OPTIONS = ["CA", "NY", "TX", "FL", "IL", "NJ", "PA", "OH", "GA", "VA", "NC", "WA", "CO", "AZ", "NV", "MA"]
LIST_STATUS_OPTIONS = ["w", "f"]


@st.cache_resource
def load_engine() -> UnderwritingDecisionEngine:
    return UnderwritingDecisionEngine.from_artifacts(REPO_ROOT / "artifacts")


@st.cache_data
def load_reports() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    art_dir = REPO_ROOT / "artifacts"
    metrics_path = art_dir / "metrics.json"
    psi_path = art_dir / "psi_report.json"
    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    psi_data = json.loads(psi_path.read_text(encoding="utf-8")) if psi_path.exists() else []
    return metrics_data, psi_data


@st.cache_data
def load_oot_sample(n_rows: int = 100) -> pd.DataFrame | None:
    parquet_path = REPO_ROOT / "data" / "processed" / "lending_club_matured.parquet"
    if not parquet_path.exists():
        return None
    df = pd.read_parquet(parquet_path)
    df = df.sort_values("issue_d").reset_index(drop=True)
    oot_tail = df.tail(int(len(df) * 0.15))
    return oot_tail[ORIGINATION_FEATURES].sample(n=min(n_rows, len(oot_tail)), random_state=42).reset_index(drop=True)


def _init_form_state(preset_name: str = "Borderline Manual Review") -> None:
    if "preset_loaded" not in st.session_state:
        _apply_preset(preset_name)


def _apply_preset(preset_name: str) -> None:
    vals = PRESET_APPLICANTS[preset_name]
    for k, v in vals.items():
        st.session_state[f"inp_{k}"] = v
    st.session_state["preset_loaded"] = preset_name


def _build_shap_figure(drivers: list[dict[str, Any]]) -> go.Figure:
    ordered = sorted(drivers, key=lambda d: abs(float(d["shap_value"])))
    labels = [f"{d['feature']} ({d['ecoa_code']})" for d in ordered]
    vals = [float(d["shap_value"]) for d in ordered]
    colors = ["#c53030" if v >= 0 else "#2f855a" for v in vals]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Local SHAP Drivers (Log-Odds Impact on Default Risk)",
        xaxis_title="SHAP Value (Negative = Safer | Positive = Riskier)",
        yaxis_title="",
        height=390,
        margin={"l": 10, "r": 45, "t": 45, "b": 35},
    )
    fig.add_vline(x=0.0, line_width=1.2, line_color="#4a5568")
    return fig


def main() -> None:
    engine = load_engine()
    metrics_data, psi_data = load_reports()
    _init_form_state()

    st.title("Credit Risk Underwriting & Explainability Copilot")
    st.caption(
        f"Champion: **{engine.bundle['model_name']} ({engine.bundle['calibration_method']} calibrated)** | "
        f"Portfolio Cutoff `tau*` = **{engine.tau_star:.1%}** | "
        f"Empirical Train LGD = **{engine.lgd:.1%}** | "
        f"Out-of-Time Test: **2014-07 to 2014-12**"
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Live Underwriting Copilot",
            "Batch Portfolio Scoring",
            "Model Benchmark, Calibration & Profit",
            "Global SHAP & PSI Drift",
        ]
    )

    with tab1:
        st.subheader("1. Applicant Profile & Presets")
        pcols = st.columns(len(PRESET_APPLICANTS))
        for col, pname in zip(pcols, PRESET_APPLICANTS.keys()):
            if col.button(f"Load: {pname}", use_container_width=True):
                _apply_preset(pname)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Loan Terms**")
            loan_amnt = st.number_input("Loan Amount ($)", min_value=500.0, max_value=40000.0, step=500.0, key="inp_loan_amnt")
            term = st.selectbox("Term (Months)", options=[36, 60], key="inp_term")
            int_rate = st.slider("Interest Rate (%)", min_value=5.0, max_value=28.0, step=0.1, key="inp_int_rate")
            installment = compute_monthly_installment(loan_amnt, int_rate, term)
            st.info(f"Auto-calculated monthly installment: **\\${installment:,.2f}/mo**")
            purpose = st.selectbox("Loan Purpose", options=PURPOSE_OPTIONS, key="inp_purpose")
            initial_list_status = st.selectbox("Listing Channel", options=LIST_STATUS_OPTIONS, key="inp_initial_list_status")

        with c2:
            st.markdown("**Income, Debt & Employment**")
            annual_inc = st.number_input("Annual Income ($)", min_value=5000.0, max_value=500000.0, step=2000.0, key="inp_annual_inc")
            dti = st.slider("Debt-to-Income Ratio (DTI %)", min_value=0.0, max_value=45.0, step=0.5, key="inp_dti")
            emp_missing = st.checkbox("Employment Length Unreported (NaN)", key="inp_emp_missing")
            emp_length = st.slider(
                "Employment Length (Years)", min_value=0.5, max_value=10.0, step=0.5, key="inp_emp_length", disabled=emp_missing
            )
            home_ownership = st.selectbox("Home Ownership", options=HOME_OPTIONS, key="inp_home_ownership")
            verification_status = st.selectbox("Income Verification", options=VERIF_OPTIONS, key="inp_verification_status")
            addr_state = st.selectbox("Borrower State", options=STATE_OPTIONS, key="inp_addr_state")

        with c3:
            st.markdown("**Credit Bureau History**")
            credit_history_months = st.slider("Credit History Length (Months)", min_value=6.0, max_value=600.0, step=6.0, key="inp_credit_history_months")
            revol_bal = st.number_input("Revolving Balance ($)", min_value=0.0, max_value=200000.0, step=500.0, key="inp_revol_bal")
            total_rev_hi_lim = st.number_input("Total Revolving Credit Limit ($)", min_value=0.0, max_value=300000.0, step=1000.0, key="inp_total_rev_hi_lim")
            revol_util = st.slider("Revolving Utilization (%)", min_value=0.0, max_value=120.0, step=0.5, key="inp_revol_util")
            tot_cur_bal = st.number_input("Total Current Balance Across Accounts ($)", min_value=0.0, max_value=1000000.0, step=5000.0, key="inp_tot_cur_bal")
            tot_coll_amt = st.number_input("Collection Amounts Owed ($)", min_value=0.0, max_value=25000.0, step=50.0, key="inp_tot_coll_amt")
            open_acc = st.number_input("Open Credit Accounts", min_value=0.0, max_value=50.0, step=1.0, key="inp_open_acc")
            total_acc = st.number_input("Total Credit Accounts", min_value=1.0, max_value=100.0, step=1.0, key="inp_total_acc")
            inq_last_6mths = st.slider("Credit Inquiries (Last 6 Months)", min_value=0.0, max_value=10.0, step=1.0, key="inp_inq_last_6mths")
            delinq_2yrs = st.number_input("Delinquencies (Last 2 Years)", min_value=0.0, max_value=15.0, step=1.0, key="inp_delinq_2yrs")
            pub_rec = st.number_input("Public Records", min_value=0.0, max_value=10.0, step=1.0, key="inp_pub_rec")
            never_delinq = st.checkbox("Never Delinquent / Clean Bureau (mths_since_last_delinq = NaN)", key="inp_never_delinq")
            mths_since_last_delinq = st.slider(
                "Months Since Last Delinquency", min_value=1.0, max_value=120.0, step=1.0, key="inp_mths_since_last_delinq", disabled=never_delinq
            )

        applicant_payload: dict[str, Any] = {
            "loan_amnt": float(loan_amnt),
            "term": float(term),
            "int_rate": float(int_rate),
            "installment": float(installment),
            "emp_length": None if emp_missing else float(emp_length),
            "home_ownership": home_ownership,
            "annual_inc": float(annual_inc),
            "verification_status": verification_status,
            "purpose": purpose,
            "addr_state": addr_state,
            "dti": float(dti),
            "delinq_2yrs": float(delinq_2yrs),
            "inq_last_6mths": float(inq_last_6mths),
            "mths_since_last_delinq": None if never_delinq else float(mths_since_last_delinq),
            "open_acc": float(open_acc),
            "pub_rec": float(pub_rec),
            "revol_bal": float(revol_bal),
            "revol_util": float(revol_util),
            "total_acc": float(total_acc),
            "initial_list_status": initial_list_status,
            "tot_coll_amt": float(tot_coll_amt),
            "tot_cur_bal": float(tot_cur_bal),
            "total_rev_hi_lim": float(total_rev_hi_lim),
            "credit_history_months": float(credit_history_months),
        }

        result = engine.score_applicant(applicant_payload)

        st.divider()
        st.subheader("2. Real-Time Underwriting Decision & Unit Economics")
        dec = result["decision"]
        if dec == "APPROVE":
            st.success(f"**DECISION: APPROVE** ({result['risk_tier']}) — Calibrated PD **{result['calibrated_pd']:.2%}** is below portfolio cutoff.")
        elif dec == "MANUAL_REVIEW":
            st.warning(f"**DECISION: MANUAL REVIEW** ({result['risk_tier']}) — Calibrated PD **{result['calibrated_pd']:.2%}** is inside the manual-review band around `tau*` ({result['approval_threshold']:.1%}).")
        else:
            st.error(f"**DECISION: DECLINE** ({result['risk_tier']}) — Calibrated PD **{result['calibrated_pd']:.2%}** exceeds approval threshold.")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Calibrated PD", f"{result['calibrated_pd']:.2%}", delta=f"Cutoff {result['approval_threshold']:.1%}", delta_color="off")
        k2.metric("Expected Profit ($)", f"${result['expected_profit_usd']:+,.2f}", delta=f"{result['expected_roi_pct']:+.2f}% ROI")
        k3.metric("Loan-Level EP > 0 Policy", result["ep_policy_decision"])
        k4.metric("Monthly Payment", f"${result['installment_used']:,.2f}")

        left, right = st.columns([1.25, 1.0])
        with left:
            st.plotly_chart(_build_shap_figure(result["local_shap_drivers"]), use_container_width=True)
        with right:
            st.markdown("#### ECOA Adverse Action Reason Codes")
            if result["ecoa_adverse_reasons"]:
                ecoa_df = pd.DataFrame(result["ecoa_adverse_reasons"])
                st.dataframe(ecoa_df, use_container_width=True, hide_index=True)
            else:
                st.info("No positive-risk SHAP adverse factors triggered.")

            rec = result["counterfactual_recourse"]
            st.markdown("#### Counterfactual Recourse Recommendation")
            if rec.get("recourse_needed"):
                st.info(
                    f"**Suggested Offer/Profile Adjustment:** {rec['recommended_action']}\n\n"
                    f"Projected PD: **{rec['current_pd']:.2%} -> {rec['new_pd']:.2%}** "
                    f"(Target <= **{rec['target_pd']:.2%}**)"
                )
            else:
                st.success(rec["recommended_action"])

        with st.expander("Audit-Safe Credit Committee Underwriting Memo", expanded=True):
            st.markdown(result["copilot_memo"])
            st.download_button(
                "Download Underwriting Memo (.md)",
                data=result["copilot_memo"],
                file_name="underwriting_memo.md",
                mime="text/markdown",
            )

        st.divider()
        st.subheader("3. Interactive What-If Offer Negotiator")
        w1, w2, w3, w4 = st.columns(4)
        loan_scale_pct = w1.slider("Adjust Loan Amount (%)", min_value=50, max_value=120, value=100, step=5)
        whatif_term = w2.selectbox("What-If Term (Months)", options=[36, 60], index=0 if term == 36 else 1)
        whatif_dti = w3.slider("What-If DTI (%)", min_value=0.0, max_value=45.0, value=float(dti), step=0.5)
        whatif_util = w4.slider("What-If Utilization (%)", min_value=0.0, max_value=120.0, value=float(revol_util), step=1.0)

        overrides = {
            "loan_amnt": round(float(loan_amnt) * (loan_scale_pct / 100.0), 2),
            "term": float(whatif_term),
            "dti": float(whatif_dti),
            "revol_util": float(whatif_util),
        }
        whatif = engine.simulate_what_if(applicant_payload, overrides)
        scen = whatif["scenario"]

        s1, s2, s3 = st.columns(3)
        s1.metric("Scenario Calibrated PD", f"{scen['calibrated_pd']:.2%}", delta=f"{whatif['delta_pd']:+.2%}", delta_color="inverse")
        s2.metric("Scenario Expected Profit", f"${scen['expected_profit_usd']:+,.2f}", delta=f"${whatif['delta_expected_profit_usd']:+,.2f}")
        s3.metric("Scenario Decision", scen["decision"], delta="Changed!" if whatif["decision_changed"] else "Unchanged", delta_color="off")

    with tab2:
        st.subheader("Batch Loan Portfolio Underwriting")
        st.caption("Upload an origination CSV or score a 100-loan Out-of-Time (2014-07..2014-12) sample immediately.")
        uploaded = st.file_uploader("Upload Origination CSV", type=["csv"])
        use_sample = st.checkbox("Use 100-Loan OOT Test Sample (when no file uploaded)", value=True)

        batch_df: pd.DataFrame | None = None
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
        elif use_sample:
            batch_df = load_oot_sample(100)

        if batch_df is not None and not batch_df.empty:
            scored_df, summary = engine.score_batch(batch_df)
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Loans Scored", f"{summary['n_loans']:,}")
            b2.metric("Approval Rate (Cutoff)", f"{summary['approval_rate_pct']:.1f}%", delta=f"{summary['approved_count']} approved")
            b3.metric("EP > 0 Profitable Loans", f"{summary['ep_positive_loans']:,}", delta=f"${summary['ep_positive_profit_usd']:+,.0f} EP")
            b4.metric("Average Calibrated PD", f"{summary['avg_calibrated_pd_pct']:.2f}%")

            fig_hist = go.Figure(go.Histogram(x=scored_df["calibrated_pd"], nbinsx=25, marker_color="#2b6cb0"))
            fig_hist.add_vline(x=engine.tau_star, line_dash="dash", line_color="#c53030", annotation_text=f"tau*={engine.tau_star:.2%}")
            fig_hist.update_layout(title="Portfolio Calibrated PD Distribution", xaxis_title="Calibrated PD", yaxis_title="Loans", height=320)
            st.plotly_chart(fig_hist, use_container_width=True)

            st.dataframe(scored_df, use_container_width=True, height=320)
            st.download_button(
                "Download Scored Portfolio CSV",
                data=scored_df.to_csv(index=False),
                file_name="scored_underwriting_portfolio.csv",
                mime="text/csv",
            )
        else:
            st.info("Upload a CSV file or keep the OOT sample toggle enabled.")

    with tab3:
        st.subheader("Out-of-Time Model Leaderboard, Calibration & Business Profit")
        if metrics_data:
            st.markdown("#### OOT Test Discrimination & Calibration (`2014-07..2014-12`, 34,988 matured loans)")
            st.dataframe(pd.DataFrame(metrics_data.get("oot_test_models", [])).round(4), use_container_width=True, hide_index=True)

            col_cal, col_biz = st.columns(2)
            with col_cal:
                st.markdown("#### Validation Calibration Method Selection (3-Fold CV)")
                st.dataframe(pd.DataFrame(metrics_data.get("calibration_validation_cv", [])).round(4), use_container_width=True, hide_index=True)
            with col_biz:
                st.markdown("#### OOT Business Policy Profit Comparison")
                st.dataframe(pd.DataFrame(metrics_data.get("oot_business_policies", [])).round(2), use_container_width=True, hide_index=True)

            plots_dir = REPO_ROOT / "artifacts" / "plots"
            p1, p2, p3 = st.columns(3)
            for col, fname, cap in [
                (p1, "roc_pr_curves.png", "OOT Test ROC & PR Curves"),
                (p2, "calibration_curve.png", "OOT Reliability / Calibration Curve"),
                (p3, "profit_threshold_curve.png", "Validation Profit vs. PD Cutoff"),
            ]:
                img_path = plots_dir / fname
                if img_path.exists():
                    col.image(str(img_path), caption=cap, use_container_width=True)
        else:
            st.warning("No metrics.json found in artifacts/. Run `python -m credit_risk.train` first.")

    with tab4:
        st.subheader("Global SHAP Risk Drivers & PSI Drift Monitoring (`Train` vs. `OOT Test`)")
        g1, g2 = st.columns(2)
        with g1:
            if metrics_data.get("top_shap_features"):
                st.markdown("#### Top 20 Global SHAP Drivers")
                st.dataframe(pd.DataFrame(metrics_data["top_shap_features"]).round(4), use_container_width=True, hide_index=True)
            shap_img = REPO_ROOT / "artifacts" / "plots" / "shap_summary.png"
            if shap_img.exists():
                st.image(str(shap_img), caption="Global TreeSHAP Summary", use_container_width=True)
        with g2:
            if psi_data:
                st.markdown("#### Population Stability Index (PSI) Report")
                st.dataframe(pd.DataFrame(psi_data).round(4), use_container_width=True, hide_index=True)
            psi_img = REPO_ROOT / "artifacts" / "plots" / "psi_drift.png"
            if psi_img.exists():
                st.image(str(psi_img), caption="PSI Drift Monitoring", use_container_width=True)


if __name__ == "__main__":
    main()
