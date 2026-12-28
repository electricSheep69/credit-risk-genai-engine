"""Deterministic TreeSHAP adverse-action reason codes (RBI RAAI / underwriting explainability).

Maps positive log-odds TreeSHAP feature contributions to standardized, plain-English
adverse-action reason codes without involving an LLM.
"""

from __future__ import annotations

from collections.abc import Mapping

REASON_CODE_MAP: dict[str, tuple[str, str]] = {
    "loan_to_income_calc": (
        "AA01",
        "Requested loan amount is high relative to verified annual income",
    ),
    "loan_percent_income": (
        "AA02",
        "Loan-to-income ratio exceeds prudent underwriting thresholds",
    ),
    "person_income": (
        "AA03",
        "Annual income level indicates elevated repayment burden",
    ),
    "loan_int_rate": (
        "AA04",
        "Assigned interest rate reflects higher credit risk pricing",
    ),
    "prior_default_flag": (
        "AA05",
        "Historical default recorded on credit file",
    ),
    "person_emp_length": (
        "AA06",
        "Shorter or unstable employment tenure relative to loan profile",
    ),
    "cb_person_cred_hist_length": (
        "AA07",
        "Limited credit bureau history length",
    ),
    "person_age": (
        "AA08",
        "Borrower demographic/profile tenure correlated with higher observed risk",
    ),
    "loan_amnt": (
        "AA09",
        "Requested principal exposure increases loss severity",
    ),
    "person_home_ownership_RENT": (
        "AA10",
        "Lack of home equity / mortgaged collateral increases credit risk",
    ),
    "person_home_ownership_MORTGAGE": (
        "AA10",
        "Existing mortgage obligations increase debt-service sensitivity",
    ),
    "person_home_ownership_OWN": (
        "AA10",
        "Home ownership profile differed from lower-risk baseline",
    ),
    "person_home_ownership_OTHER": (
        "AA10",
        "Unverified or non-standard housing status",
    ),
}


def _lookup_reason(feature: str) -> tuple[str, str]:
    if feature in REASON_CODE_MAP:
        return REASON_CODE_MAP[feature]
    if feature.startswith("loan_grade_"):
        grade = feature.removeprefix("loan_grade_")
        return (
            "AA11",
            f"Internal credit grade ({grade}) indicates elevated historical default risk",
        )
    if feature.startswith("loan_intent_"):
        intent = feature.removeprefix("loan_intent_").replace("_", " ").lower()
        return (
            "AA12",
            f"Loan purpose ({intent}) carries higher historical default incidence",
        )
    return ("AA99", f"Risk factor '{feature}' increased predicted default probability")


def get_adverse_action_reasons(
    shap_by_feature: Mapping[str, float],
    top_n: int = 3,
) -> list[dict[str, object]]:
    """Return top-N deterministic adverse-action codes from positive SHAP contributions.

    Only features that *increase* predicted default risk (SHAP > 0) are emitted.
    """
    positive = [
        (feat, float(val))
        for feat, val in shap_by_feature.items()
        if float(val) > 0.0
    ]
    positive.sort(key=lambda item: item[1], reverse=True)

    reasons: list[dict[str, object]] = []
    seen_codes: set[str] = set()
    for feat, val in positive:
        code, description = _lookup_reason(feat)
        if code in seen_codes:
            continue
        seen_codes.add(code)
        reasons.append(
            {
                "code": code,
                "feature": feat,
                "shap_impact": round(val, 4),
                "description": description,
            }
        )
        if len(reasons) >= top_n:
            break
    return reasons
