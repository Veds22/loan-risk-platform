"""
Pydantic models defining the API's input and output contract.

Input schema design:
--------------------
Clients submit RAW loan application features — not preprocessed,
not SHAP-pruned, not scaled. The API handles all transformation
internally. This is the correct production design: callers should
not need to know anything about how the model works internally.

The fields here correspond to the raw pre-preprocessing columns that
the fitted ColumnTransformer (preprocessor.joblib) was trained on.
Specifically: numeric features, sub_grade (ordinal), and the 7 nominal
categorical columns defined in preprocess.py.

Optional fields default to None — the preprocessor handles imputation
via SimpleImputer(strategy="median"/"most_frequent"), so missing values
are expected and handled, not errors.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Input schema
# ---------------------------------------------------------------------------

class LoanApplication(BaseModel):
    """
    Raw loan application features submitted by the client.

    All fields match the pre-preprocessing column schema your
    ColumnTransformer was fitted on. Optional fields map to columns
    where missingness is valid and handled by the preprocessor.
    """

    # Core loan terms
    loan_amnt: float = Field(..., gt=0, description="Requested loan amount in USD")
    term: str = Field(..., description="Loan term: '36 months' or '60 months'")
    int_rate: Optional[float] = Field(None, ge=0, le=100, description="Interest rate (%)")
    installment: Optional[float] = Field(None, gt=0, description="Monthly installment (USD)")

    # Grade / sub-grade
    sub_grade: str = Field(
        ...,
        description="Loan sub-grade, e.g. 'A1', 'B3', 'G5'"
    )

    # Employment
    emp_length: Optional[str] = Field(
        None,
        description="Employment length: '< 1 year', '1 year', ..., '10+ years'"
    )
    annual_inc: Optional[float] = Field(None, ge=0, description="Annual income (USD)")

    # Housing
    home_ownership: str = Field(
        ...,
        description="Home ownership status: RENT, OWN, MORTGAGE, OTHER"
    )

    # Verification
    verification_status: str = Field(
        ...,
        description="Income verification: Verified, Source Verified, Not Verified"
    )

    # Loan purpose
    purpose: str = Field(
        ...,
        description="Loan purpose: debt_consolidation, credit_card, home_improvement, etc."
    )

    # Geographic
    addr_state: str = Field(..., description="Borrower's US state abbreviation, e.g. 'CA'")

    # Credit history
    dti: Optional[float] = Field(None, ge=0, description="Debt-to-income ratio")
    delinq_2yrs: Optional[float] = Field(None, ge=0, description="Delinquencies in past 2 years")
    earliest_cr_line: Optional[str] = Field(None, description="Earliest credit line date")
    fico_range_low: Optional[float] = Field(None, ge=300, le=850, description="FICO score lower bound")
    fico_range_high: Optional[float] = Field(None, ge=300, le=850, description="FICO score upper bound")
    inq_last_6mths: Optional[float] = Field(None, ge=0, description="Inquiries in last 6 months")
    mths_since_last_delinq: Optional[float] = Field(None, ge=0)
    mths_since_last_record: Optional[float] = Field(None, ge=0)
    open_acc: Optional[float] = Field(None, ge=0, description="Open credit lines")
    pub_rec: Optional[float] = Field(None, ge=0, description="Public derogatory records")
    revol_bal: Optional[float] = Field(None, ge=0, description="Revolving balance (USD)")
    revol_util: Optional[float] = Field(None, ge=0, le=100, description="Revolving utilization (%)")
    total_acc: Optional[float] = Field(None, ge=0, description="Total credit lines")
    initial_list_status: str = Field(..., description="Loan listing status: w or f")
    application_type: str = Field(..., description="Individual or Joint App")
    disbursement_method: str = Field(..., description="Cash or DirectPay")

    # Additional numeric features (present in transformed data)
    out_prncp: Optional[float] = Field(None, ge=0)
    out_prncp_inv: Optional[float] = Field(None, ge=0)
    total_pymnt: Optional[float] = Field(None, ge=0)
    total_pymnt_inv: Optional[float] = Field(None, ge=0)
    total_rec_prncp: Optional[float] = Field(None, ge=0)
    total_rec_int: Optional[float] = Field(None, ge=0)
    total_rec_late_fee: Optional[float] = Field(None, ge=0)
    recoveries: Optional[float] = Field(None, ge=0)
    collection_recovery_fee: Optional[float] = Field(None, ge=0)
    last_pymnt_amnt: Optional[float] = Field(None, ge=0)
    collections_12_mths_ex_med: Optional[float] = Field(None, ge=0)
    acc_now_delinq: Optional[float] = Field(None, ge=0)
    tot_coll_amt: Optional[float] = Field(None, ge=0)
    tot_cur_bal: Optional[float] = Field(None, ge=0)
    total_rev_hi_lim: Optional[float] = Field(None, ge=0)

    @field_validator("term")
    @classmethod
    def validate_term(cls, v: str) -> str:
        allowed = {"36 months", "60 months"}
        if v not in allowed:
            raise ValueError(f"term must be one of {allowed}, got '{v}'")
        return v

    @field_validator("home_ownership")
    @classmethod
    def validate_home_ownership(cls, v: str) -> str:
        allowed = {"RENT", "OWN", "MORTGAGE", "OTHER", "NONE", "ANY"}
        if v.upper() not in allowed:
            raise ValueError(f"home_ownership must be one of {allowed}")
        return v.upper()

    model_config = {
        "json_schema_extra": {
            "example": {
                "loan_amnt": 15000.0,
                "term": "36 months",
                "int_rate": 13.49,
                "installment": 509.35,
                "sub_grade": "C3",
                "emp_length": "5 years",
                "annual_inc": 72000.0,
                "home_ownership": "RENT",
                "verification_status": "Verified",
                "purpose": "debt_consolidation",
                "addr_state": "CA",
                "dti": 18.5,
                "delinq_2yrs": 0.0,
                "fico_range_low": 690.0,
                "fico_range_high": 694.0,
                "inq_last_6mths": 1.0,
                "open_acc": 8.0,
                "pub_rec": 0.0,
                "revol_bal": 14500.0,
                "revol_util": 65.2,
                "total_acc": 20.0,
                "initial_list_status": "w",
                "application_type": "Individual",
                "disbursement_method": "Cash",
            }
        }
    }


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

class PredictionResponse(BaseModel):
    """
    API response for a single loan application prediction.

    Returns both the raw probability and a bucketed risk tier so
    downstream systems can use whichever representation they need.
    The model metadata fields allow callers to log which model version
    produced each prediction — essential for audit trails in production.
    """
    default_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability of default (0=Fully Paid, 1=Default)",
    )
    risk_tier: Literal["low", "medium", "high"] = Field(
        ...,
        description="Business risk bucket: low (<0.2), medium (0.2-0.5), high (>0.5)",
    )
    prediction: int = Field(
        ...,
        description="Binary prediction at configured threshold (0=Fully Paid, 1=Default)",
    )
    model_name: str = Field(..., description="Name of the model in MLflow Registry")
    model_version: str = Field(..., description="Version of the model that produced this prediction")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str
    model_version: str


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    model_uri: str
    n_features: int
    feature_set: str
    prediction_threshold: float