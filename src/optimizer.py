import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OOF_PREDICTIONS_PATH = BASE_DIR / "data" / "processed" / "oof_predictions.parquet"
PREDICTIONS_PATH = BASE_DIR / "data" / "processed" / "test_predictions.parquet"
CURVE_OUTPUT_PATH = BASE_DIR / "data" / "processed" / "cutoff_curve.parquet"
SENSITIVITY_OUTPUT_PATH = BASE_DIR / "data" / "processed" / "sensitivity_grid.parquet"
FAIRNESS_OUTPUT_PATH = BASE_DIR / "data" / "processed" / "fairness_audit.parquet"
SUMMARY_OUTPUT_PATH = BASE_DIR / "data" / "processed" / "optimization_summary.json"

DEFAULT_LGD = 0.60
DEFAULT_TERM_YEARS = 1.0
DEFAULT_COST_OF_FUNDS = 0.00  # Set >0 to model net interest spread over funding cost


def calculate_loan_economics(
    df: pd.DataFrame,
    lgd: float = DEFAULT_LGD,
    term_years: float = DEFAULT_TERM_YEARS,
    cost_of_funds: float = DEFAULT_COST_OF_FUNDS,
) -> pd.DataFrame:
    """Add per-loan Expected Profit and Realized Profit columns.

    Parameters
    ----------
    lgd : float
        Loss Given Default (fraction of principal lost if borrower defaults).
    term_years : float
        Effective interest-earning horizon in years.
    cost_of_funds : float
        Annualized funding cost subtracted from gross coupon (e.g. 0.05 = 5%).
    """
    out = df.copy()
    net_rate = (out["loan_int_rate"] / 100.0) - cost_of_funds
    net_interest_rev = out["loan_amnt"] * net_rate * term_years
    loss_if_default = out["loan_amnt"] * lgd

    # Ex-ante expected profit: E[Profit] = (1 - PD)*NetInterest - PD*LGD*Principal
    out["expected_profit"] = (1.0 - out["pd_prob"]) * net_interest_rev - (
        out["pd_prob"] * loss_if_default
    )

    # Ex-post realized P&L on actual outcomes
    out["realized_profit"] = np.where(
        out["actual_default"] == 0,
        net_interest_rev,
        -loss_if_default,
    )
    return out


def evaluate_cutoffs(
    df: pd.DataFrame,
    lgd: float = DEFAULT_LGD,
    term_years: float = DEFAULT_TERM_YEARS,
    cost_of_funds: float = DEFAULT_COST_OF_FUNDS,
    min_cutoff: float = 0.05,
    max_cutoff: float = 0.95,
    step: float = 0.01,
) -> pd.DataFrame:
    """Sweep PD approval cutoffs (approve if pd_prob <= cutoff) and aggregate portfolio P&L."""
    econ_df = calculate_loan_economics(
        df, lgd=lgd, term_years=term_years, cost_of_funds=cost_of_funds
    )
    total_loans = len(econ_df)
    cutoffs = np.round(np.arange(min_cutoff, max_cutoff + 1e-9, step), 2)

    rows = []
    for cutoff in cutoffs:
        approved = econ_df[econ_df["pd_prob"] <= cutoff]
        n_approved = len(approved)

        rows.append(
            {
                "pd_cutoff": float(cutoff),
                "approved_loans": int(n_approved),
                "approval_rate_pct": round((n_approved / total_loans) * 100, 2)
                if total_loans > 0
                else 0.0,
                "approved_default_rate_pct": (
                    round(approved["actual_default"].mean() * 100, 2)
                    if n_approved > 0
                    else 0.0
                ),
                "total_expected_profit": round(float(approved["expected_profit"].sum()), 2),
                "total_realized_profit": round(float(approved["realized_profit"].sum()), 2),
            }
        )

    return pd.DataFrame(rows)


def select_optimal_cutoff(
    oof_df: pd.DataFrame,
    lgd: float = DEFAULT_LGD,
    term_years: float = DEFAULT_TERM_YEARS,
    cost_of_funds: float = DEFAULT_COST_OF_FUNDS,
    objective: str = "expected_profit",
) -> tuple[float, pd.DataFrame]:
    """Select optimal PD cutoff strictly on out-of-fold validation predictions."""
    if objective not in ("expected_profit", "realized_profit"):
        raise ValueError(f"Unsupported objective: {objective}")
    oof_curve = evaluate_cutoffs(
        oof_df, lgd=lgd, term_years=term_years, cost_of_funds=cost_of_funds
    )
    col = f"total_{objective}"
    best_cutoff = float(oof_curve.loc[oof_curve[col].idxmax(), "pd_cutoff"])
    return best_cutoff, oof_curve


def build_sensitivity_grid(
    oof_df: pd.DataFrame,
    test_df: pd.DataFrame,
    lgd_values: tuple[float, ...] = (0.40, 0.60, 0.80),
    cof_values: tuple[float, ...] = (0.00, 0.04, 0.06, 0.08),
    term_years: float = DEFAULT_TERM_YEARS,
) -> pd.DataFrame:
    """Select cutoff* on OOF per (LGD, CoF) scenario and evaluate once on holdout test set."""
    rows = []
    for lgd in lgd_values:
        for cof in cof_values:
            star_cutoff, _ = select_optimal_cutoff(
                oof_df,
                lgd=lgd,
                term_years=term_years,
                cost_of_funds=cof,
                objective="expected_profit",
            )
            test_curve = evaluate_cutoffs(
                test_df, lgd=lgd, term_years=term_years, cost_of_funds=cof
            )
            star_row = test_curve.loc[
                (test_curve["pd_cutoff"] - star_cutoff).abs().idxmin()
            ]
            naive_row = test_curve.loc[test_curve["pd_cutoff"] == 0.50].iloc[0]
            lift_usd = float(
                star_row["total_realized_profit"] - naive_row["total_realized_profit"]
            )
            denom = abs(float(naive_row["total_realized_profit"]))
            lift_pct = (lift_usd / denom) * 100 if denom > 0 else 0.0
            rows.append(
                {
                    "lgd_pct": round(lgd * 100, 0),
                    "cost_of_funds_pct": round(cof * 100, 0),
                    "oof_cutoff_star": round(star_cutoff, 2),
                    "test_approval_rate_pct": float(star_row["approval_rate_pct"]),
                    "test_approved_default_rate_pct": float(
                        star_row["approved_default_rate_pct"]
                    ),
                    "test_profit_at_050": float(naive_row["total_realized_profit"]),
                    "test_profit_at_star": float(star_row["total_realized_profit"]),
                    "profit_lift_usd": round(lift_usd, 2),
                    "profit_lift_pct": round(lift_pct, 2),
                }
            )
    return pd.DataFrame(rows)


def compute_fairness_audit(test_df: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    """Compute demographic parity & equalized odds metrics across key borrower segments."""
    df = test_df.copy()
    df["approved"] = (df["pd_prob"] <= cutoff).astype(int)
    df["rejected"] = 1 - df["approved"]

    df["age_band"] = pd.cut(
        df["person_age"],
        bins=[0, 24, 34, 44, np.inf],
        labels=["<25", "25-34", "35-44", "45+"],
    ).astype(str)
    df["income_quartile"] = pd.qcut(
        df["person_income"],
        q=4,
        labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"],
    ).astype(str)

    rows = []
    for dimension in ("age_band", "income_quartile", "person_home_ownership"):
        group_rates = df.groupby(dimension)["approved"].mean()
        best_rate = float(group_rates.max()) if not group_rates.empty else 0.0

        for group, grp in df.groupby(dimension, sort=True):
            actual_pos = grp[grp["actual_default"] == 1]
            actual_neg = grp[grp["actual_default"] == 0]
            approval_rate = float(grp["approved"].mean())
            # Equalized odds terms (positive event = default -> rejection)
            tpr = float(actual_pos["rejected"].mean()) if len(actual_pos) > 0 else np.nan
            fpr = float(actual_neg["rejected"].mean()) if len(actual_neg) > 0 else np.nan
            dir_ratio = (approval_rate / best_rate) if best_rate > 0 else np.nan
            rows.append(
                {
                    "dimension": dimension,
                    "group": str(group),
                    "loans": len(grp),
                    "actual_default_rate_pct": round(float(grp["actual_default"].mean()) * 100, 2),
                    "approval_rate_pct": round(approval_rate * 100, 2),
                    "disparate_impact_ratio": round(dir_ratio, 3) if not np.isnan(dir_ratio) else None,
                    "tpr_default_rejected_pct": round(tpr * 100, 2) if not np.isnan(tpr) else None,
                    "fpr_good_rejected_pct": round(fpr * 100, 2) if not np.isnan(fpr) else None,
                }
            )
    return pd.DataFrame(rows)


def run_optimization(
    lgd: float = DEFAULT_LGD,
    term_years: float = DEFAULT_TERM_YEARS,
    cost_of_funds: float = DEFAULT_COST_OF_FUNDS,
) -> dict[str, Any]:
    oof_df = pd.read_parquet(OOF_PREDICTIONS_PATH)
    test_df = pd.read_parquet(PREDICTIONS_PATH)

    # 1. Select cutoff* strictly on out-of-fold validation predictions
    oof_cutoff_exp, _ = select_optimal_cutoff(
        oof_df, lgd=lgd, term_years=term_years, cost_of_funds=cost_of_funds, objective="expected_profit"
    )
    oof_cutoff_real, _ = select_optimal_cutoff(
        oof_df, lgd=lgd, term_years=term_years, cost_of_funds=cost_of_funds, objective="realized_profit"
    )

    # 2. Evaluate ONCE on untouched holdout test set
    test_curve = evaluate_cutoffs(
        test_df, lgd=lgd, term_years=term_years, cost_of_funds=cost_of_funds
    )
    test_curve.to_parquet(CURVE_OUTPUT_PATH, index=False)

    star_row = test_curve.loc[(test_curve["pd_cutoff"] - oof_cutoff_exp).abs().idxmin()]
    star_real_row = test_curve.loc[(test_curve["pd_cutoff"] - oof_cutoff_real).abs().idxmin()]
    naive_row = test_curve.loc[test_curve["pd_cutoff"] == 0.50].iloc[0]
    oracle_row = test_curve.loc[test_curve["total_realized_profit"].idxmax()]

    lift_exp = float(star_row["total_realized_profit"] - naive_row["total_realized_profit"])
    lift_exp_pct = (lift_exp / abs(float(naive_row["total_realized_profit"]))) * 100

    # 3. Sensitivity grid across LGD x Cost of Funds
    sensitivity_df = build_sensitivity_grid(oof_df, test_df, term_years=term_years)
    sensitivity_df.to_parquet(SENSITIVITY_OUTPUT_PATH, index=False)

    # 4. Fairness audit at frozen OOF-selected cutoff*
    fairness_df = compute_fairness_audit(test_df, cutoff=oof_cutoff_exp)
    fairness_df.to_parquet(FAIRNESS_OUTPUT_PATH, index=False)

    summary = {
        "policy": {
            "lgd": lgd,
            "term_years": term_years,
            "cost_of_funds": cost_of_funds,
        },
        "naive_050_test": naive_row.to_dict(),
        "oof_selected_expected_cutoff": oof_cutoff_exp,
        "oof_selected_expected_test": star_row.to_dict(),
        "oof_selected_expected_lift_usd": round(lift_exp, 2),
        "oof_selected_expected_lift_pct": round(lift_exp_pct, 2),
        "oof_selected_realized_cutoff": oof_cutoff_real,
        "oof_selected_realized_test": star_real_row.to_dict(),
        "in_sample_test_oracle_diagnostic": oracle_row.to_dict(),
    }
    SUMMARY_OUTPUT_PATH.write_text(json.dumps(summary, indent=2) + "\n")

    print(
        f"=== Leak-Free Portfolio Cutoff Optimization "
        f"(LGD={lgd:.0%}, CoF={cost_of_funds:.0%}, Term={term_years} yr) ==="
    )
    print("\nNaive Baseline (PD <= 0.50, Holdout):")
    print(f"  Approval Rate   : {naive_row['approval_rate_pct']:.2f}% ({int(naive_row['approved_loans']):,} loans)")
    print(f"  Default Rate    : {naive_row['approved_default_rate_pct']:.2f}%")
    print(f"  Realized Profit : ${naive_row['total_realized_profit']:,.2f}")

    print(f"\nFrozen OOF Cutoff* (Expected Profit, PD <= {oof_cutoff_exp:.2f}, Holdout):")
    print(f"  Approval Rate   : {star_row['approval_rate_pct']:.2f}% ({int(star_row['approved_loans']):,} loans)")
    print(f"  Default Rate    : {star_row['approved_default_rate_pct']:.2f}%")
    print(f"  Expected Profit : ${star_row['total_expected_profit']:,.2f}")
    print(f"  Realized Profit : ${star_row['total_realized_profit']:,.2f}")
    print(f"  Holdout Lift    : +${lift_exp:,.2f} ({lift_exp_pct:+.2f}% vs. 0.50)")

    print(f"\nFrozen OOF Cutoff* (Realized Profit, PD <= {oof_cutoff_real:.2f}, Holdout):")
    print(f"  Realized Profit : ${star_real_row['total_realized_profit']:,.2f}")

    print(f"\n(Diagnostic only — in-sample test oracle peak at PD <= {oracle_row['pd_cutoff']:.2f}: "
          f"${oracle_row['total_realized_profit']:,.2f})")

    print("\n--- Sensitivity Grid (LGD x Cost of Funds, OOF cutoff* evaluated on Holdout) ---")
    print(sensitivity_df.to_string(index=False))

    print("\n--- Fairness Audit (at frozen OOF cutoff*) ---")
    print(fairness_df.to_string(index=False))
    return summary


if __name__ == "__main__":
    run_optimization()
