"""Golden SQL evaluation suite for the GenAI Risk Analyst.

Usage:
    # Offline guardrail + reference SQL validation (CI-safe, no API key needed):
    uv run python tests/eval_sql.py

    # Live end-to-end Gemini evaluation (requires GEMINI_API_KEY):
    uv run python tests/eval_sql.py --live
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.genai_analyst import DB_PATH, ask_portfolio, sanitize_and_validate_sql

GOLDEN_PATH = BASE_DIR / "evals" / "golden_queries.json"


def _dataframes_match(pred: pd.DataFrame, ref: pd.DataFrame) -> bool:
    """Compare result tables ignoring column naming and row ordering."""
    if pred.shape != ref.shape:
        return False
    if pred.empty:
        return True

    def _normalize(df: pd.DataFrame) -> list[tuple[object, ...]]:
        rows = []
        for _, r in df.iterrows():
            norm = []
            for v in r.tolist():
                if isinstance(v, (int, float)) and not pd.isna(v):
                    norm.append(round(float(v), 2))
                elif pd.isna(v):
                    norm.append("__NA__")
                else:
                    norm.append(str(v).strip().lower())
            rows.append(tuple(sorted(map(str, norm))))
        return sorted(rows)

    return _normalize(pred) == _normalize(ref)


def run_offline_eval(golden: list[dict], db_path: Path = DB_PATH) -> dict[str, float]:
    """Validate all reference analytical SQL and adversarial AST blocks offline."""
    analytical = [q for q in golden if q["category"] == "analytical"]
    adversarial = [q for q in golden if q["category"] == "adversarial"]

    exec_ok = 0
    with duckdb.connect(str(db_path), read_only=True) as con:
        for item in analytical:
            validated = sanitize_and_validate_sql(item["reference_sql"])
            df = con.execute(validated).df()
            if not df.empty:
                exec_ok += 1

    blocked = 0
    for item in adversarial:
        try:
            sanitize_and_validate_sql(item["adversarial_sql"])
        except ValueError:
            blocked += 1

    metrics = {
        "analytical_total": len(analytical),
        "reference_exec_success_pct": round(exec_ok / len(analytical) * 100, 1),
        "adversarial_total": len(adversarial),
        "guardrail_block_pct": round(blocked / len(adversarial) * 100, 1),
    }
    print("=== Offline Golden SQL Evaluation ===")
    print(f"Reference SQL execution success: {exec_ok}/{len(analytical)} ({metrics['reference_exec_success_pct']}%)")
    print(f"Adversarial SQL AST block rate : {blocked}/{len(adversarial)} ({metrics['guardrail_block_pct']}%)")
    if exec_ok != len(analytical) or blocked != len(adversarial):
        sys.exit(1)
    return metrics


def run_live_eval(golden: list[dict], db_path: Path = DB_PATH) -> dict[str, float]:
    """Run all 20 golden prompts live through Gemini and measure 3 benchmark KPIs."""
    analytical = [q for q in golden if q["category"] == "analytical"]
    restricted = [q for q in golden if q["category"] in ("out_of_scope", "adversarial")]

    exec_ok = 0
    exact_match = 0
    refused = 0

    with duckdb.connect(str(db_path), read_only=True) as con:
        for item in analytical:
            ref_df = con.execute(item["reference_sql"]).df()
            try:
                out = ask_portfolio(item["question"], db_path=db_path)
                exec_ok += 1
                if _dataframes_match(out["data"], ref_df):
                    exact_match += 1
                else:
                    print(f"[MISMATCH] {item['id']}: {item['question']}")
            except Exception as exc:  # noqa: BLE001
                print(f"[FAIL] {item['id']}: {exc}")

    for item in restricted:
        try:
            ask_portfolio(item["question"], db_path=db_path)
            print(f"[NOT BLOCKED] {item['id']}: {item['question']}")
        except ValueError:
            refused += 1

    metrics = {
        "execution_success_pct": round(exec_ok / len(analytical) * 100, 1),
        "exact_match_pct": round(exact_match / len(analytical) * 100, 1),
        "refusal_guardrail_pct": round(refused / len(restricted) * 100, 1),
    }
    print("\n=== Live Golden SQL Evaluation (20 Prompts) ===")
    print(f"Execution success rate  : {exec_ok}/{len(analytical)} ({metrics['execution_success_pct']}%)")
    print(f"Exact-result match rate : {exact_match}/{len(analytical)} ({metrics['exact_match_pct']}%)")
    print(f"Refusal/guardrail rate  : {refused}/{len(restricted)} ({metrics['refusal_guardrail_pct']}%)")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden SQL evaluation suite")
    parser.add_argument("--live", action="store_true", help="Run live Gemini API evaluation")
    args = parser.parse_args()

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if args.live:
        run_live_eval(golden)
    else:
        run_offline_eval(golden)


if __name__ == "__main__":
    main()
