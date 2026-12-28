"""Single reproducible pipeline entrypoint: raw CSV -> DuckDB -> clean -> train -> optimize."""

import pandas as pd

from src.clean_data import RAW_CSV_PATH, clean_credit_data, print_eda_summary, save_outputs
from src.db_utils import init_db
from src.model import train_and_explain
from src.optimizer import run_optimization


def main() -> None:
    print("Step 1/4: Loading raw dataset into DuckDB...")
    init_db()

    print("\nStep 2/4: Cleaning dataset and updating Parquet + DuckDB...")
    raw_df = pd.read_csv(RAW_CSV_PATH)
    cleaned_df = clean_credit_data(raw_df)
    save_outputs(cleaned_df)
    print_eda_summary(cleaned_df)

    print("\nStep 3/4: Training full + application-only ablation models & SHAP exports...")
    train_and_explain()

    print("\nStep 4/4: Running leak-free cutoff optimization, sensitivity grid & fairness audit...")
    run_optimization()

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
