"""Integration tests for the FastAPI backend and Streamlit Underwriting Copilot UI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from credit_risk.api import create_app
from credit_risk.predict import UnderwritingDecisionEngine, compute_monthly_installment


PRIME_PAYLOAD = {
    "loan_amnt": 12000.0,
    "term": 36,
    "int_rate": 7.9,
    "annual_inc": 98000.0,
    "dti": 10.5,
    "emp_length": 8.0,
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
    "mths_since_last_delinq": None,
}

HIGH_RISK_PAYLOAD = {
    "loan_amnt": 28000.0,
    "term": 60,
    "int_rate": 23.99,
    "annual_inc": 36000.0,
    "dti": 31.5,
    "emp_length": None,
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
    "mths_since_last_delinq": 6.0,
}


def test_pmt_installment_helper():
    pmt = compute_monthly_installment(12000.0, 12.0, 36.0)
    assert 398.0 <= pmt <= 399.0


def test_fastapi_underwriting_endpoints():
    engine = UnderwritingDecisionEngine.from_artifacts()
    client = TestClient(create_app(engine=engine))

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["model_name"] == "xgboost"
    assert h.json()["calibration_method"] == "sigmoid"

    m = client.get("/metrics")
    assert m.status_code == 200
    assert "oot_test_models" in m.json()["metrics"]
    assert len(m.json()["psi_report"]) >= 15

    r_prime = client.post("/underwrite", json=PRIME_PAYLOAD)
    assert r_prime.status_code == 200
    d_prime = r_prime.json()
    assert d_prime["decision"] == "APPROVE"
    assert d_prime["installment_used"] > 0.0
    assert len(d_prime["local_shap_drivers"]) == 10
    assert "Credit Risk Underwriting Memo" in d_prime["copilot_memo"]

    r_high = client.post("/underwrite", json=HIGH_RISK_PAYLOAD)
    assert r_high.status_code == 200
    d_high = r_high.json()
    assert d_high["calibrated_pd"] > d_prime["calibrated_pd"]
    assert d_high["decision"] == "DECLINE"
    assert d_high["counterfactual_recourse"]["recourse_needed"] is True
    assert len(d_high["ecoa_adverse_reasons"]) >= 1

    r_wif = client.post(
        "/what-if",
        json={
            "applicant": HIGH_RISK_PAYLOAD,
            "overrides": {"loan_amnt": 15000.0, "term": 36.0, "dti": 16.0},
        },
    )
    assert r_wif.status_code == 200
    wif = r_wif.json()
    assert wif["delta_pd"] < 0.0
    assert wif["scenario"]["calibrated_pd"] < wif["baseline"]["calibrated_pd"]

    r_batch = client.post("/underwrite/batch", json={"applicants": [PRIME_PAYLOAD, HIGH_RISK_PAYLOAD]})
    assert r_batch.status_code == 200
    batch = r_batch.json()
    assert batch["summary"]["n_loans"] == 2
    assert len(batch["loans"]) == 2


def test_streamlit_copilot_renders_without_error():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(app_path, default_timeout=45)
    at.run()
    assert not at.exception
