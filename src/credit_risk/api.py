"""FastAPI REST service for the Credit Risk Underwriting & Explainability Copilot."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from credit_risk.config import find_repo_root
from credit_risk.predict import UnderwritingDecisionEngine


class LoanApplication(BaseModel):
    """Origination-time borrower & loan application payload (zero post-origination leakage fields)."""

    loan_amnt: float = Field(15000.0, gt=0, le=100000)
    term: float = Field(36.0, gt=0)
    int_rate: float = Field(12.5, ge=0.0, le=50.0)
    installment: float | None = Field(None, description="Auto-computed via PMT if omitted or <= 0.")
    emp_length: float | None = Field(6.0, ge=0.0, le=50.0)
    home_ownership: str = Field("MORTGAGE")
    annual_inc: float = Field(72000.0, ge=0.0)
    verification_status: str = Field("Source Verified")
    purpose: str = Field("debt_consolidation")
    addr_state: str = Field("CA")
    dti: float = Field(15.5, ge=0.0, le=100.0)
    delinq_2yrs: float = Field(0.0, ge=0.0)
    inq_last_6mths: float = Field(1.0, ge=0.0)
    mths_since_last_delinq: float | None = Field(None, ge=0.0)
    open_acc: float = Field(10.0, ge=0.0)
    pub_rec: float = Field(0.0, ge=0.0)
    revol_bal: float = Field(11500.0, ge=0.0)
    revol_util: float = Field(48.0, ge=0.0, le=200.0)
    total_acc: float = Field(22.0, ge=0.0)
    initial_list_status: str = Field("w")
    tot_coll_amt: float | None = Field(0.0, ge=0.0)
    tot_cur_bal: float | None = Field(125000.0, ge=0.0)
    total_rev_hi_lim: float | None = Field(28000.0, ge=0.0)
    credit_history_months: float = Field(168.0, ge=0.0)


class WhatIfRequest(BaseModel):
    applicant: LoanApplication
    overrides: dict[str, Any] = Field(default_factory=dict)


class BatchUnderwriteRequest(BaseModel):
    applicants: list[LoanApplication]


@lru_cache(maxsize=1)
def get_engine() -> UnderwritingDecisionEngine:
    return UnderwritingDecisionEngine.from_artifacts()


def create_app(engine: UnderwritingDecisionEngine | None = None) -> FastAPI:
    app = FastAPI(
        title="Credit Risk Underwriting & Explainability Copilot API",
        version="1.0.0",
        description=(
            "Calibrated probability of default (PD), Expected Profit unit economics, "
            "TreeSHAP local drivers, ECOA Adverse Action Notice codes, and Counterfactual Recourse."
        ),
    )
    app.state.engine = engine

    def _resolve_engine() -> UnderwritingDecisionEngine:
        if app.state.engine is None:
            app.state.engine = get_engine()
        return app.state.engine

    @app.get("/health")
    def health() -> dict[str, Any]:
        eng = _resolve_engine()
        return {
            "status": "ok",
            "model_name": eng.bundle["model_name"],
            "calibration_method": eng.bundle["calibration_method"],
            "approval_threshold_tau_star": round(eng.tau_star, 4),
            "empirical_lgd": round(eng.lgd, 4),
            "train_date_range": eng.bundle.get("train_date_range"),
            "val_date_range": eng.bundle.get("val_date_range"),
            "test_date_range": eng.bundle.get("test_date_range"),
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        art_dir = find_repo_root() / "artifacts"
        metrics_path = art_dir / "metrics.json"
        psi_path = art_dir / "psi_report.json"
        if not metrics_path.exists():
            raise HTTPException(status_code=404, detail="metrics.json not found. Run `python -m credit_risk.train`.")
        payload: dict[str, Any] = {
            "metrics": json.loads(metrics_path.read_text(encoding="utf-8")),
            "psi_report": json.loads(psi_path.read_text(encoding="utf-8")) if psi_path.exists() else [],
        }
        return payload

    @app.post("/underwrite")
    def underwrite(application: LoanApplication) -> dict[str, Any]:
        eng = _resolve_engine()
        return eng.score_applicant(application.model_dump())

    @app.post("/what-if")
    def what_if(req: WhatIfRequest) -> dict[str, Any]:
        eng = _resolve_engine()
        return eng.simulate_what_if(req.applicant.model_dump(), req.overrides)

    @app.post("/underwrite/batch")
    def underwrite_batch(req: BatchUnderwriteRequest) -> dict[str, Any]:
        if not req.applicants:
            raise HTTPException(status_code=400, detail="applicants list cannot be empty.")
        eng = _resolve_engine()
        scored_df, summary = eng.score_batch([a.model_dump() for a in req.applicants])
        cols = ["loan_amnt", "term", "int_rate", "installment", "calibrated_pd", "decision", "risk_tier", "expected_profit_usd", "ep_policy_decision"]
        return {
            "summary": summary,
            "loans": scored_df[cols].to_dict(orient="records"),
        }

    return app


app = create_app()
