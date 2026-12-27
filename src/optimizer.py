from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PREDICTIONS_PATH = BASE_DIR / "data" / "processed" / "test_predictions.parquet"
CURVE_OUTPUT_PATH = BASE_DIR / "data" / "processed" / "cutoff_curve.parquet"


def calculate_loan_economics(
    df: pd.DataFrame,
    lgd: float = 0.60,
    term_years: float = 1.0,
) -> pd.DataFrame:
    """
    Add per-loan Expected Profit and Realized Profit columns.

    Parameters
    ----------
    lgd : float
        Loss Given Default (fraction of principal lost if borrower defaults; 0.60 = 60%).
    term_years : float
        Effective interest-earning horizon in years.
    """
    out = df.copy()
    interest_rev = out["loan_amnt"] * (out["loan_int_rate"] / 100.0) * term_years
    loss_if_default = out["loan_amnt"] * lgd

    # Prescriptive metric (ex-ante): E[Profit] = (1 - PD)*Interest - PD*LGD*Principal
    out["expected_profit"] = (1.0 - out["pd_prob"]) * interest_rev - (
        out["pd_prob"] * loss_if_default
    )

    # Backtest metric (ex-post): actual realized P&L on holdout set
    out["realized_profit"] = np.where(
        out["actual_default"] == 0,
        interest_rev,
        -loss_if_default,
    )
    return out


def evaluate_cutoffs(
    df: pd.DataFrame,
    lgd: float = 0.60,
    term_years: float = 1.0,
    min_cutoff: float = 0.05,
    max_cutoff: float = 0.95,
    step: float = 0.01,
) -> pd.DataFrame:
    """Sweep PD approval cutoffs (approve if pd_prob <= cutoff) and aggregate portfolio P&L."""
    econ_df = calculate_loan_economics(df, lgd=lgd, term_years=term_years)
    total_loans = len(econ_df)
    cutoffs = np.round(np.arange(min_cutoff, max_cutoff + 1e-9, step), 2)

    rows = []
    for cutoff in cutoffs:
        approved = econ_df[econ_df["pd_prob"] <= cutoff]
        n_approved = len(approved)

        rows.append(
            {
                "pd_cutoff": cutoff,
                "approved_loans": n_approved,
                "approval_rate_pct": round((n_approved / total_loans) * 100, 2),
                "approved_default_rate_pct": (
                    round(approved["actual_default"].mean() * 100, 2)
                    if n_approved > 0
                    else 0.0
                ),
                "total_expected_profit": round(approved["expected_profit"].sum(), 2),
                "total_realized_profit": round(approved["realized_profit"].sum(), 2),
            }
        )

    return pd.DataFrame(rows)


def run_optimization(lgd: float = 0.60, term_years: float = 1.0) -> None:
    df = pd.read_parquet(PREDICTIONS_PATH)
    curve_df = evaluate_cutoffs(df, lgd=lgd, term_years=term_years)
    curve_df.to_parquet(CURVE_OUTPUT_PATH, index=False)

    # Best cutoff by realized holdout profit
    best_row = curve_df.loc[curve_df["total_realized_profit"].idxmax()]
    naive_row = curve_df.loc[curve_df["pd_cutoff"] == 0.50].iloc[0]

    profit_lift = best_row["total_realized_profit"] - naive_row["total_realized_profit"]
    pct_lift = (
        (profit_lift / abs(naive_row["total_realized_profit"])) * 100
        if naive_row["total_realized_profit"] != 0
        else 0.0
    )

    print(f"=== Portfolio Cutoff Optimization (LGD={lgd:.0%}, Term={term_years} yr) ===")
    print(f"\nNaive Cutoff (PD <= 0.50):")
    print(f"  Approval Rate   : {naive_row['approval_rate_pct']:.2f}% ({int(naive_row['approved_loans']):,} loans)")
    print(f"  Default Rate    : {naive_row['approved_default_rate_pct']:.2f}%")
    print(f"  Realized Profit : ${naive_row['total_realized_profit']:,.2f}")

    print(f"\nOptimal Cutoff (PD <= {best_row['pd_cutoff']:.2f}):")
    print(f"  Approval Rate   : {best_row['approval_rate_pct']:.2f}% ({int(best_row['approved_loans']):,} loans)")
    print(f"  Default Rate    : {best_row['approved_default_rate_pct']:.2f}%")
    print(f"  Realized Profit : ${best_row['total_realized_profit']:,.2f}")

    print(f"\nNet Profit Lift   : +${profit_lift:,.2f} ({pct_lift:+.2f}% vs. naive 0.50)")
    print(f"Saved cutoff curve -> {CURVE_OUTPUT_PATH}")


if __name__ == "__main__":
    run_optimization()