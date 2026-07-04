"""
tests/test_api.py

API test suite for loan-risk-platform inference API.

Test categories:
    1. Operations endpoints (/health, /model-info)
    2. Predict — happy path (valid complete input)
    3. Predict — partial input (missing optional fields → imputation)
    4. Predict — input validation (Pydantic schema enforcement)
    5. Predict — output contract (response shape and value ranges)
    6. Predict — edge cases (boundary values)

Why test these specifically?
    - /health and /model-info verify the singleton loaded correctly
    - Happy path confirms the full pipeline works end to end
    - Partial input tests that the preprocessor's imputation is invoked
      correctly — a common silent failure if optional fields are
      handled incorrectly before reaching the ColumnTransformer
    - Validation tests confirm Pydantic is actually rejecting bad input,
      not silently passing it through
    - Output contract tests ensure the response schema never breaks,
      regardless of what the model returns internally
    - Edge cases surface silent failure modes at boundary values

Usage:
    # Run from project root with API already running on port 8000
    uv run python tests/test_api.py

    # Or run individual test groups
    uv run python tests/test_api.py --group health
    uv run python tests/test_api.py --group predict
    uv run python tests/test_api.py --group validation
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import requests

BASE_URL = "http://localhost:8000"


# ---------------------------------------------------------------------------
# Shared test input — realistic Lending Club loan application
# ---------------------------------------------------------------------------

VALID_APPLICATION = {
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

# High-risk profile — low income, high DTI, poor FICO, delinquencies
HIGH_RISK_APPLICATION = {
    **VALID_APPLICATION,
    "annual_inc": 18000.0,
    "dti": 38.5,
    "fico_range_low": 580.0,
    "fico_range_high": 584.0,
    "delinq_2yrs": 3.0,
    "inq_last_6mths": 5.0,
    "revol_util": 92.0,
    "sub_grade": "F4",
    "int_rate": 28.5,
}

# Low-risk profile — high income, low DTI, excellent FICO
LOW_RISK_APPLICATION = {
    **VALID_APPLICATION,
    "annual_inc": 180000.0,
    "dti": 4.2,
    "fico_range_low": 790.0,
    "fico_range_high": 794.0,
    "delinq_2yrs": 0.0,
    "inq_last_6mths": 0.0,
    "revol_util": 8.0,
    "sub_grade": "A1",
    "int_rate": 6.5,
}


# ---------------------------------------------------------------------------
# Test runner utilities
# ---------------------------------------------------------------------------

class TestResult:
    def __init__(self) -> None:
        self.passed: int = 0
        self.failed: int = 0
        self.errors: list[str] = []

    def ok(self, name: str) -> None:
        self.passed += 1
        print(f"  ✓ {name}")

    def fail(self, name: str, reason: str) -> None:
        self.failed += 1
        self.errors.append(f"{name}: {reason}")
        print(f"  ✗ {name}")
        print(f"    → {reason}")

    def summary(self) -> None:
        total = self.passed + self.failed
        print(f"\n{'='*55}")
        print(f"Results: {self.passed}/{total} passed")
        if self.errors:
            print("\nFailed tests:")
            for e in self.errors:
                print(f"  • {e}")
        print("=" * 55)


def assert_eq(result: TestResult, name: str, actual: Any, expected: Any) -> None:
    if actual == expected:
        result.ok(name)
    else:
        result.fail(name, f"expected {expected!r}, got {actual!r}")


def assert_in_range(
    result: TestResult, name: str, value: float, lo: float, hi: float
) -> None:
    if lo <= value <= hi:
        result.ok(name)
    else:
        result.fail(name, f"expected {value:.4f} to be in [{lo}, {hi}]")


def assert_in(result: TestResult, name: str, value: Any, collection: Any) -> None:
    if value in collection:
        result.ok(name)
    else:
        result.fail(name, f"expected {value!r} to be in {collection}")


# ---------------------------------------------------------------------------
# Test group 1: Operations endpoints
# ---------------------------------------------------------------------------

def test_health(result: TestResult) -> None:
    print("\n[1] Health endpoint")
    resp = requests.get(f"{BASE_URL}/health", timeout=10)

    assert_eq(result, "GET /health returns 200", resp.status_code, 200)

    data = resp.json()
    assert_eq(result, "status is 'ok'", data.get("status"), "ok")
    assert_eq(result, "model_loaded is True", data.get("model_loaded"), True)
    assert_in(result, "model_name present", "model_name", data)
    assert_in(result, "model_version present", "model_version", data)


def test_model_info(result: TestResult) -> None:
    print("\n[2] Model-info endpoint")
    resp = requests.get(f"{BASE_URL}/model-info", timeout=10)

    assert_eq(result, "GET /model-info returns 200", resp.status_code, 200)

    data = resp.json()
    assert_eq(result, "model_name is correct",
              data.get("model_name"), "loan_default_xgboost_tuned")
    assert_eq(result, "model_version is '1'", data.get("model_version"), "1")
    assert_in(result, "n_features present", "n_features", data)
    assert_in(result, "model_uri present", "model_uri", data)
    assert_in(result, "prediction_threshold present", "prediction_threshold", data)

    n_features = data.get("n_features", 0)
    if n_features > 0:
        result.ok(f"n_features is non-zero ({n_features})")
    else:
        result.fail("n_features is non-zero", f"got {n_features}")


# ---------------------------------------------------------------------------
# Test group 2: Predict — happy path
# ---------------------------------------------------------------------------

def test_predict_happy_path(result: TestResult) -> None:
    print("\n[3] Predict — happy path (complete valid input)")
    resp = requests.post(
        f"{BASE_URL}/predict",
        json=VALID_APPLICATION,
        timeout=30,
    )

    assert_eq(result, "POST /predict returns 200", resp.status_code, 200)

    data = resp.json()
    assert_in(result, "default_probability in response", "default_probability", data)
    assert_in(result, "risk_tier in response", "risk_tier", data)
    assert_in(result, "prediction in response", "prediction", data)
    assert_in(result, "model_name in response", "model_name", data)
    assert_in(result, "model_version in response", "model_version", data)

    prob = data.get("default_probability", -1)
    assert_in_range(result, "probability in [0, 1]", prob, 0.0, 1.0)

    assert_in(
        result, "risk_tier is valid value",
        data.get("risk_tier"), {"low", "medium", "high"}
    )
    assert_in(
        result, "prediction is binary (0 or 1)",
        data.get("prediction"), {0, 1}
    )

    print(f"    → probability={prob:.4f}, "
          f"tier={data.get('risk_tier')}, "
          f"prediction={data.get('prediction')}")


# ---------------------------------------------------------------------------
# Test group 3: Predict — risk ordering
# ---------------------------------------------------------------------------

def test_predict_risk_ordering(result: TestResult) -> None:
    print("\n[4] Predict — risk ordering (high risk > low risk probability)")

    high_resp = requests.post(
        f"{BASE_URL}/predict", json=HIGH_RISK_APPLICATION, timeout=30
    )
    low_resp = requests.post(
        f"{BASE_URL}/predict", json=LOW_RISK_APPLICATION, timeout=30
    )

    assert_eq(result, "high-risk request returns 200", high_resp.status_code, 200)
    assert_eq(result, "low-risk request returns 200", low_resp.status_code, 200)

    if high_resp.status_code == 200 and low_resp.status_code == 200:
        high_prob = high_resp.json().get("default_probability", 0)
        low_prob = low_resp.json().get("default_probability", 1)

        print(f"    → high-risk prob={high_prob:.4f}, low-risk prob={low_prob:.4f}")

        if high_prob > low_prob:
            result.ok("high-risk profile scores higher probability than low-risk")
        else:
            result.fail(
                "high-risk profile scores higher probability than low-risk",
                f"high={high_prob:.4f} was NOT greater than low={low_prob:.4f} — "
                "model may not be discriminating between risk profiles as expected"
            )


# ---------------------------------------------------------------------------
# Test group 4: Predict — partial input (optional fields omitted)
# ---------------------------------------------------------------------------

def test_predict_partial_input(result: TestResult) -> None:
    print("\n[5] Predict — partial input (optional fields omitted)")

    # Only required fields — all Optional fields omitted
    # Tests that preprocessor's SimpleImputer handles None correctly
    minimal = {
        "loan_amnt": 10000.0,
        "term": "36 months",
        "sub_grade": "B2",
        "home_ownership": "RENT",
        "verification_status": "Not Verified",
        "purpose": "credit_card",
        "addr_state": "NY",
        "initial_list_status": "w",
        "application_type": "Individual",
        "disbursement_method": "Cash",
    }

    resp = requests.post(f"{BASE_URL}/predict", json=minimal, timeout=30)
    assert_eq(result, "minimal input returns 200", resp.status_code, 200)

    if resp.status_code == 200:
        prob = resp.json().get("default_probability", -1)
        assert_in_range(result, "probability in [0,1] with partial input", prob, 0.0, 1.0)
        print(f"    → probability={prob:.4f} with all optional fields omitted")


# ---------------------------------------------------------------------------
# Test group 5: Input validation (Pydantic schema enforcement)
# ---------------------------------------------------------------------------

def test_input_validation(result: TestResult) -> None:
    print("\n[6] Input validation (Pydantic schema rejection)")

    # Missing required field — should return 422
    missing_required = {k: v for k, v in VALID_APPLICATION.items() if k != "loan_amnt"}
    resp = requests.post(f"{BASE_URL}/predict", json=missing_required, timeout=10)
    assert_eq(result, "missing required field returns 422", resp.status_code, 422)

    # Invalid term value — should return 422
    bad_term = {**VALID_APPLICATION, "term": "48 months"}
    resp = requests.post(f"{BASE_URL}/predict", json=bad_term, timeout=10)
    assert_eq(result, "invalid term value returns 422", resp.status_code, 422)

    # Negative loan amount — should return 422 (gt=0 constraint)
    negative_loan = {**VALID_APPLICATION, "loan_amnt": -5000.0}
    resp = requests.post(f"{BASE_URL}/predict", json=negative_loan, timeout=10)
    assert_eq(result, "negative loan_amnt returns 422", resp.status_code, 422)

    # FICO out of range — should return 422 (ge=300, le=850)
    bad_fico = {**VALID_APPLICATION, "fico_range_low": 200.0}
    resp = requests.post(f"{BASE_URL}/predict", json=bad_fico, timeout=10)
    assert_eq(result, "FICO below 300 returns 422", resp.status_code, 422)

    # Empty body — should return 422
    resp = requests.post(
        f"{BASE_URL}/predict",
        json={},
        headers={"Content-Type": "application/json"},
        timeout=10,
    )
    assert_eq(result, "empty body returns 422", resp.status_code, 422)

    # Wrong content type — should return 422
    resp = requests.post(
        f"{BASE_URL}/predict",
        data="not json",
        headers={"Content-Type": "text/plain"},
        timeout=10,
    )
    assert_eq(result, "wrong content-type returns 4xx", resp.status_code in {415, 422}, True)


# ---------------------------------------------------------------------------
# Test group 6: Edge cases
# ---------------------------------------------------------------------------

def test_edge_cases(result: TestResult) -> None:
    print("\n[7] Edge cases")

    # 60-month term (vs default 36)
    sixty_month = {**VALID_APPLICATION, "term": "60 months"}
    resp = requests.post(f"{BASE_URL}/predict", json=sixty_month, timeout=30)
    assert_eq(result, "60-month term returns 200", resp.status_code, 200)

    # Unknown addr_state (handle_unknown='ignore' in encoder)
    unknown_state = {**VALID_APPLICATION, "addr_state": "ZZ"}
    resp = requests.post(f"{BASE_URL}/predict", json=unknown_state, timeout=30)
    assert_eq(result, "unknown addr_state handled gracefully", resp.status_code, 200)

    # Very high loan amount
    big_loan = {**VALID_APPLICATION, "loan_amnt": 40000.0}
    resp = requests.post(f"{BASE_URL}/predict", json=big_loan, timeout=30)
    assert_eq(result, "large loan amount returns 200", resp.status_code, 200)

    # G5 sub-grade (worst/highest risk grade in the ordinal encoder)
    worst_grade = {**VALID_APPLICATION, "sub_grade": "G5"}
    resp = requests.post(f"{BASE_URL}/predict", json=worst_grade, timeout=30)
    assert_eq(result, "G5 sub_grade (worst) returns 200", resp.status_code, 200)

    # A1 sub-grade (best grade)
    best_grade = {**VALID_APPLICATION, "sub_grade": "A1"}
    resp = requests.post(f"{BASE_URL}/predict", json=best_grade, timeout=30)
    assert_eq(result, "A1 sub_grade (best) returns 200", resp.status_code, 200)

    # Compare A1 vs G5 probability ordering
    if worst_grade and best_grade:
        g5_resp = requests.post(f"{BASE_URL}/predict", json=worst_grade, timeout=30)
        a1_resp = requests.post(f"{BASE_URL}/predict", json=best_grade, timeout=30)
        if g5_resp.status_code == 200 and a1_resp.status_code == 200:
            g5_prob = g5_resp.json().get("default_probability", 0)
            a1_prob = a1_resp.json().get("default_probability", 1)
            print(f"    → G5 prob={g5_prob:.4f}, A1 prob={a1_prob:.4f}")
            if g5_prob > a1_prob:
                result.ok("G5 sub_grade scores higher probability than A1")
            else:
                result.fail(
                    "G5 sub_grade scores higher probability than A1",
                    f"G5={g5_prob:.4f} was NOT greater than A1={a1_prob:.4f}"
                )


# ---------------------------------------------------------------------------
# Test group 7: Rate limiting
# ---------------------------------------------------------------------------

def test_rate_limiting(result: TestResult) -> None:
    """
    Verifies per-endpoint rate limiting behavior:
    - /health is never rate limited (used by uptime/liveness probes)
    - /predict enforces its configured limit and returns 429 once exceeded

    Note: this test intentionally does not assert on the exact request
    number where 429 first appears, since prior test groups in the same
    run may have already consumed part of the rate limit window. It
    asserts that a burst large enough to exceed the limit produces at
    least one 429, which is the behavior that actually matters.
    """
    print("\n[8] Rate limiting")

    # Burst well past any reasonable configured limit (e.g. 10/minute)
    # to reliably trigger a 429 regardless of quota already consumed.
    burst_size = 20
    status_codes = []
    for _ in range(burst_size):
        resp = requests.post(f"{BASE_URL}/predict", json=VALID_APPLICATION, timeout=30)
        status_codes.append(resp.status_code)

    saw_429 = 429 in status_codes
    if saw_429:
        result.ok(f"/predict returns 429 after burst of {burst_size} requests")
    else:
        result.fail(
            f"/predict returns 429 after burst of {burst_size} requests",
            f"no 429 seen; status codes were {status_codes} — "
            "rate limiter may not be applied, or limit is too permissive"
        )

    # 429 response should still follow the standard error JSON contract
    if saw_429:
        idx_429 = status_codes.index(429)
        # Re-fire one more to inspect the actual body shape
        resp = requests.post(f"{BASE_URL}/predict", json=VALID_APPLICATION, timeout=30)
        if resp.status_code == 429:
            data = resp.json()
            assert_in(result, "429 response has 'detail' field", "detail", data)
            assert_in(result, "429 response has 'path' field", "path", data)
        else:
            result.fail(
                "429 response has 'detail' field",
                f"expected 429 on follow-up request, got {resp.status_code} "
                "(window may have reset between calls — timing-sensitive)"
            )

    # /health must remain unaffected by rate limiting under any load
    health_codes = []
    for _ in range(15):
        resp = requests.get(f"{BASE_URL}/health", timeout=10)
        health_codes.append(resp.status_code)

    if all(code == 200 for code in health_codes):
        result.ok("/health remains unlimited under burst load (15 requests, all 200)")
    else:
        result.fail(
            "/health remains unlimited under burst load",
            f"expected all 200, got {health_codes} — "
            "/health should never be rate limited (breaks liveness probes)"
        )
        

# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

TEST_GROUPS = {
    "health": [test_health, test_model_info],
    "predict": [test_predict_happy_path, test_predict_risk_ordering,
                test_predict_partial_input],
    "validation": [test_input_validation],
    "edge": [test_edge_cases],
    "rate_limiting": [test_rate_limiting]
}

ALL_TESTS = [
    test_health,
    test_model_info,
    test_predict_happy_path,
    test_predict_risk_ordering,
    test_predict_partial_input,
    test_input_validation,
    test_edge_cases,
    test_rate_limiting,
]


def main() -> None:
    global BASE_URL
    parser = argparse.ArgumentParser(description="Loan Risk API test suite")
    parser.add_argument(
        "--group",
        choices=list(TEST_GROUPS.keys()) + ["all"],
        default="all",
        help="Which test group to run",
    )
    parser.add_argument(
        "--base-url",
        default=BASE_URL,
        help="API base URL (default: http://localhost:8000)",
    )
    args = parser.parse_args()
    BASE_URL = args.base_url

    # Check server is reachable first
    try:
        requests.get(f"{BASE_URL}/health", timeout=5)
    except requests.exceptions.ConnectionError:
        print(f"✗ Cannot reach API at {BASE_URL}")
        print("  Ensure the API is running:")
        print("  uv run uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload")
        sys.exit(1)

    tests = TEST_GROUPS.get(args.group, ALL_TESTS) if args.group != "all" else ALL_TESTS

    result = TestResult()
    print(f"\nRunning {len(tests)} test group(s) against {BASE_URL}")
    print("=" * 55)

    for test_fn in tests:
        try:
            test_fn(result)
        except Exception as e:
            result.fail(test_fn.__name__, f"Unexpected exception: {e}")

    result.summary()
    sys.exit(0 if result.failed == 0 else 1)
    


if __name__ == "__main__":
    main()
