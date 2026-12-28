import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.adverse_action import get_adverse_action_reasons
from src.genai_analyst import (
    check_numeric_grounding,
    log_audit_event,
    sanitize_and_validate_sql,
)
from src.model import build_decile_table, compute_ece, compute_ks_statistic
from src.optimizer import (
    build_sensitivity_grid,
    calculate_loan_economics,
    compute_fairness_audit,
    evaluate_cutoffs,
    select_optimal_cutoff,
)


def _sample_loans_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "loan_amnt": [10_000, 20_000, 15_000, 12_000],
            "loan_int_rate": [10.0, 15.0, 8.0, 20.0],
            "pd_prob": [0.05, 0.25, 0.10, 0.60],
            "actual_default": [0, 1, 0, 1],
            "person_age": [22, 30, 40, 50],
            "person_income": [30_000, 55_000, 85_000, 120_000],
            "person_home_ownership": ["RENT", "MORTGAGE", "OWN", "RENT"],
        }
    )


def test_loan_economics_and_cost_of_funds():
    df = _sample_loans_df().iloc[[0, 1]].copy()
    econ = calculate_loan_economics(df, lgd=0.60, term_years=1.0, cost_of_funds=0.05)

    # Loan 0: net rate = 10% - 5% = 5% -> net interest = 500, LGD loss = 6000
    expected_0 = 0.95 * 500.0 - 0.05 * 6000.0
    assert np.isclose(econ.iloc[0]["expected_profit"], expected_0)
    assert np.isclose(econ.iloc[0]["realized_profit"], 500.0)

    # Loan 1 defaulted -> realized = -0.60 * 20000 = -12000
    assert np.isclose(econ.iloc[1]["realized_profit"], -12_000.0)


def test_oof_cutoff_selection_and_sensitivity_grid():
    df = _sample_loans_df()
    cutoff, curve = select_optimal_cutoff(df, lgd=0.60, objective="expected_profit")
    assert 0.05 <= cutoff <= 0.95
    assert "total_expected_profit" in curve.columns

    grid = build_sensitivity_grid(
        df, df, lgd_values=(0.40, 0.60), cof_values=(0.00, 0.05), term_years=1.0
    )
    assert len(grid) == 4
    assert {"oof_cutoff_star", "profit_lift_usd", "profit_lift_pct"}.issubset(grid.columns)

    curve_check = evaluate_cutoffs(df, lgd=0.60, cost_of_funds=0.00)
    assert (curve_check["pd_cutoff"].between(0.05, 0.95)).all()


def test_fairness_audit_outputs_expected_dimensions():
    df = _sample_loans_df()
    audit = compute_fairness_audit(df, cutoff=0.20)
    assert set(audit["dimension"]) == {"age_band", "income_quartile", "person_home_ownership"}
    assert (audit["approval_rate_pct"].between(0, 100)).all()


def test_calibration_metrics_bounds_and_deciles():
    rng = np.random.default_rng(42)
    probs = rng.uniform(0.01, 0.99, size=500)
    y_true = (rng.uniform(0, 1, size=500) < probs).astype(int)

    ks = compute_ks_statistic(y_true, probs)
    ece = compute_ece(y_true, probs, n_bins=10)
    deciles = build_decile_table(y_true, probs, n_deciles=10)

    assert 0.0 <= ks <= 1.0
    assert 0.0 <= ece <= 1.0
    assert len(deciles) == 10
    assert deciles["decile"].tolist() == list(range(1, 11))
    assert np.isclose(deciles["cum_defaults_pct"].iloc[-1], 100.0)


def test_adverse_action_codes_deterministic_and_positive_only():
    shap_map = {
        "loan_to_income_calc": 0.92,
        "loan_int_rate": 0.65,
        "person_income": -0.40,
        "prior_default_flag": 0.55,
        "loan_grade_E": 0.30,
    }
    reasons = get_adverse_action_reasons(shap_map, top_n=3)
    assert len(reasons) == 3
    assert [r["code"] for r in reasons] == ["AA01", "AA04", "AA05"]
    assert all(r["shap_impact"] > 0 for r in reasons)


def test_sql_sanitizer_allows_safe_queries_and_enforces_limit():
    sql = sanitize_and_validate_sql(
        "```sql\nSELECT loan_grade, COUNT(*) AS n FROM loans_cleaned GROUP BY loan_grade;\n```"
    )
    assert "loans_cleaned" in sql.lower()
    assert "limit 100" in sql.lower()

    cte_sql = sanitize_and_validate_sql(
        "WITH high_rate AS (SELECT * FROM loans_cleaned WHERE loan_int_rate > 15) "
        "SELECT loan_intent, COUNT(*) FROM high_rate GROUP BY loan_intent LIMIT 10"
    )
    assert "limit 10" in cte_sql.lower()


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DROP TABLE loans_cleaned",
        "DELETE FROM loans_cleaned WHERE loan_status = 1",
        "SELECT * FROM loans_cleaned; DROP TABLE loans_cleaned",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM read_parquet('secret.parquet')",
        "SELECT * FROM loans",
        "SELECT * FROM loans_cleaned a CROSS JOIN loans_cleaned b",
        "SELECT * FROM loans_cleaned a, loans_cleaned b",
        "SELECT * FROM system.main.tables",
        "SELECT * INTO new_tbl FROM loans_cleaned",
        "REFUSE: out of scope question",
        "SELECT * FROM loans_cleaned LIMIT 0",
    ],
)
def test_sql_sanitizer_blocks_unsafe_queries(bad_sql: str):
    with pytest.raises(ValueError):
        sanitize_and_validate_sql(bad_sql)


def test_numeric_grounding_check():
    result_df = pd.DataFrame(
        {
            "loan_intent": ["DEBTCONSOLIDATION", "MEDICAL"],
            "default_rate_pct": [28.68, 26.76],
            "avg_loan_amnt": [10500.50, 9200.00],
        }
    )
    good_memo = (
        "- DEBTCONSOLIDATION leads with a 28.68% default rate ($10,500.50 avg).\n"
        "- MEDICAL follows at 26.76% ($9.2K avg).\n"
        "- Tighten pricing on loans above 15%."
    )
    good_check = check_numeric_grounding(
        good_memo,
        result_df,
        question="Compare intents above 15% interest",
        sql="SELECT * FROM loans_cleaned WHERE loan_int_rate > 15",
    )
    assert good_check["grounded"] is True
    assert good_check["ungrounded_tokens"] == []

    bad_memo = "- Default rate surged to 47.90% with $999,999.00 average exposure."
    bad_check = check_numeric_grounding(bad_memo, result_df)
    assert bad_check["grounded"] is False
    assert "47.90%" in bad_check["ungrounded_tokens"]
    assert "$999,999.00" in bad_check["ungrounded_tokens"]


def test_audit_log_writes_jsonl(tmp_path: Path):
    log_file = tmp_path / "audit.jsonl"
    rec = log_audit_event(
        user_prompt="Drop table",
        validated_sql=None,
        status="blocked",
        model_used="gemini-3.5-flash-lite",
        error="forbidden",
        log_path=log_file,
    )
    assert rec["human_review_flag"] is True
    loaded = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert loaded["status"] == "blocked"
