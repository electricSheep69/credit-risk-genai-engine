from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = BASE_DIR / "data" / "raw" / "credit_risk_dataset.csv"
PROCESSED_PARQUET = BASE_DIR / "data" / "processed" / "cleaned.parquet"
DB_PATH = BASE_DIR / "data" / "processed" / "portfolio.db"


def clean_credit_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean outliers, impute missing values, and engineer risk features."""
    initial_rows = len(df)
    df = df.drop_duplicates().copy()
    dupes_removed = initial_rows - len(df)

    # 1. Remove impossible outliers (dataset contains age=144, emp_length=123)
    outlier_mask = (df["person_age"] > 100) | (df["person_emp_length"] > 60)
    outliers_removed = int(outlier_mask.sum())
    df = df.loc[~outlier_mask].copy()

    # 2. Domain-aware imputation
    # Interest rate is tightly coupled to loan_grade -> impute by grade median
    df["loan_int_rate"] = df["loan_int_rate"].fillna(
        df.groupby("loan_grade")["loan_int_rate"].transform("median")
    )
    # Employment length -> impute with overall median (robust to right-skew)
    df["person_emp_length"] = df["person_emp_length"].fillna(
        df["person_emp_length"].median()
    )

    # 3. Feature engineering
    df["prior_default_flag"] = (df["cb_person_default_on_file"] == "Y").astype(int)
    df["income_band"] = pd.cut(
        df["person_income"],
        bins=[0, 35_000, 65_000, 100_000, np.inf],
        labels=["<35k", "35k-65k", "65k-100k", "100k+"],
    ).astype(str)
    df["loan_to_income_calc"] = (df["loan_amnt"] / df["person_income"]).round(4)

    print(
        f"Cleaning complete: {initial_rows:,} -> {len(df):,} rows "
        f"({dupes_removed} duplicates, {outliers_removed} outliers removed)."
    )
    return df


def save_outputs(df: pd.DataFrame) -> None:
    """Save cleaned dataset to Parquet and refresh DuckDB table."""
    PROCESSED_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_PARQUET, index=False)

    with duckdb.connect(str(DB_PATH)) as con:
        con.execute("CREATE OR REPLACE TABLE loans_cleaned AS SELECT * FROM df;")

    print(f"Saved Parquet -> {PROCESSED_PARQUET}")
    print(f"Updated DuckDB table 'loans_cleaned' -> {DB_PATH}")


def print_eda_summary(df: pd.DataFrame) -> None:
    """Print key business-hypothesis tables for your EDA notes."""
    print(f"\nOverall Default Rate: {df['loan_status'].mean() * 100:.2f}%")

    print("\n--- Default Rate by Loan Intent ---")
    intent_summary = (
        df.groupby("loan_intent")
        .agg(
            loans=("loan_status", "count"),
            default_rate_pct=("loan_status", lambda x: round(x.mean() * 100, 2)),
            avg_int_rate=("loan_int_rate", lambda x: round(x.mean(), 2)),
        )
        .sort_values("default_rate_pct", ascending=False)
    )
    print(intent_summary.to_string())

    print("\n--- Default Rate by Home Ownership ---")
    home_summary = (
        df.groupby("person_home_ownership")
        .agg(
            loans=("loan_status", "count"),
            default_rate_pct=("loan_status", lambda x: round(x.mean() * 100, 2)),
            avg_income=("person_income", lambda x: round(x.mean(), 0)),
        )
        .sort_values("default_rate_pct", ascending=False)
    )
    print(home_summary.to_string())


if __name__ == "__main__":
    raw_df = pd.read_csv(RAW_CSV_PATH)
    cleaned_df = clean_credit_data(raw_df)
    save_outputs(cleaned_df)
    print_eda_summary(cleaned_df)