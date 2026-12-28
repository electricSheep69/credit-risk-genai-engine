from pathlib import Path

import duckdb
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = BASE_DIR / "data" / "raw" / "credit_risk_dataset.csv"
DB_PATH = BASE_DIR / "data" / "processed" / "portfolio.db"


def init_db(csv_path: Path = RAW_CSV_PATH, db_path: Path = DB_PATH) -> None:
    """Load the raw credit risk CSV into a local DuckDB database."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {csv_path}. "
            "Download 'credit_risk_dataset.csv' from Kaggle (laotse/credit-risk-dataset) "
            "and place it in data/raw/."
        )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            """
            CREATE OR REPLACE TABLE loans AS
            SELECT * FROM read_csv_auto(?, header=True);
            """,
            [str(csv_path)],
        )
    print(f"Loaded '{csv_path.name}' into '{db_path}' (table: loans).")


def run_query(sql: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Execute a read-only SQL query against the portfolio database."""
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.execute(sql).df()


def run_sanity_checks() -> None:
    """Run Day 1 baseline data quality and portfolio checks."""
    print("\n--- 1. Total Row Count ---")
    print(run_query("SELECT COUNT(*) AS total_loans FROM loans;"))

    print("\n--- 2. Missing Values by Column ---")
    null_check_sql = """
    SELECT
        COUNT(*) - COUNT(person_age) AS null_age,
        COUNT(*) - COUNT(person_income) AS null_income,
        COUNT(*) - COUNT(person_emp_length) AS null_emp_length,
        COUNT(*) - COUNT(loan_amnt) AS null_loan_amnt,
        COUNT(*) - COUNT(loan_int_rate) AS null_int_rate,
        COUNT(*) - COUNT(loan_status) AS null_loan_status
    FROM loans;
    """
    print(run_query(null_check_sql).T.rename(columns={0: "missing_count"}))

    print("\n--- 3. Default Rate & Avg Interest Rate by Loan Grade ---")
    grade_sql = """
    SELECT
        loan_grade,
        COUNT(*) AS loan_count,
        ROUND(AVG(loan_status) * 100, 2) AS default_rate_pct,
        ROUND(AVG(loan_int_rate), 2) AS avg_int_rate_pct,
        ROUND(AVG(loan_amnt), 0) AS avg_loan_amnt
    FROM loans
    GROUP BY loan_grade
    ORDER BY loan_grade;
    """
    print(run_query(grade_sql).to_string(index=False))


if __name__ == "__main__":
    init_db()
    run_sanity_checks()