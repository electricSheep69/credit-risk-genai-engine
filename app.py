import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.adverse_action import get_adverse_action_reasons
from src.genai_analyst import DEFAULT_MODEL, ask_portfolio
from src.optimizer import evaluate_cutoffs, select_optimal_cutoff


def _sync_streamlit_secrets() -> str:
    """Copy Gemini settings from st.secrets into os.environ when deployed on cloud."""
    try:
        secrets = st.secrets
        for key in ("GEMINI_API_KEY", "GEMINI_MODEL"):
            if key in secrets and not os.getenv(key):
                os.environ[key] = str(secrets[key])
    except (FileNotFoundError, KeyError, RuntimeError, AttributeError):
        # Local runs use .env / environment variables instead
        return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


ACTIVE_GEMINI_MODEL = _sync_streamlit_secrets()

st.set_page_config(
    page_title="Credit risk & GenAI decision engine",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"


@st.cache_data
def load_data() -> dict[str, object]:
    ablation = json.loads((DATA_DIR / "ablation_metrics.json").read_text(encoding="utf-8"))
    opt_summary = json.loads((DATA_DIR / "optimization_summary.json").read_text(encoding="utf-8"))
    return {
        "cleaned": pd.read_parquet(DATA_DIR / "cleaned.parquet"),
        "oof": pd.read_parquet(DATA_DIR / "oof_predictions.parquet"),
        "preds": pd.read_parquet(DATA_DIR / "test_predictions.parquet"),
        "shap_summary": pd.read_parquet(DATA_DIR / "shap_summary.parquet"),
        "shap_sample": pd.read_parquet(DATA_DIR / "shap_values_sample.parquet"),
        "deciles": pd.read_parquet(DATA_DIR / "calibration_deciles.parquet"),
        "sensitivity": pd.read_parquet(DATA_DIR / "sensitivity_grid.parquet"),
        "fairness": pd.read_parquet(DATA_DIR / "fairness_audit.parquet"),
        "ablation": ablation,
        "opt_summary": opt_summary,
    }


st.title("Explainable credit risk & GenAI decision engine")
st.caption(
    "XGBoost PD with OOF Platt calibration • Leakage ablation • "
    "Leak-free expected profit optimization • AST-guarded DuckDB Text-to-SQL"
)

try:
    bundle = load_data()
except FileNotFoundError as exc:
    st.error(
        f"Missing processed artifacts ({exc}). Run `uv run python -m src.train` first.",
        title="Data artifacts missing",
    )
    st.stop()

cleaned_df: pd.DataFrame = bundle["cleaned"]  # type: ignore[assignment]
oof_df: pd.DataFrame = bundle["oof"]  # type: ignore[assignment]
preds_df: pd.DataFrame = bundle["preds"]  # type: ignore[assignment]
shap_summary_df: pd.DataFrame = bundle["shap_summary"]  # type: ignore[assignment]
shap_sample_df: pd.DataFrame = bundle["shap_sample"]  # type: ignore[assignment]
deciles_df: pd.DataFrame = bundle["deciles"]  # type: ignore[assignment]
sensitivity_df: pd.DataFrame = bundle["sensitivity"]  # type: ignore[assignment]
fairness_df: pd.DataFrame = bundle["fairness"]  # type: ignore[assignment]
ablation_data: dict = bundle["ablation"]  # type: ignore[assignment]
opt_summary: dict = bundle["opt_summary"]  # type: ignore[assignment]

tab1, tab2, tab3, tab4 = st.tabs(
    [
        ":material/analytics: Portfolio KPIs",
        ":material/tune: Profit simulator & SHAP",
        ":material/chat: GenAI risk analyst",
        ":material/verified_user: Governance & ablation",
    ]
)

# ==============================================================================
# TAB 1: PORTFOLIO KPIs
# ==============================================================================
with tab1:
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        selected_grades = st.multiselect(
            "Filter by loan grade",
            options=sorted(cleaned_df["loan_grade"].unique()),
            default=sorted(cleaned_df["loan_grade"].unique()),
        )
    with f_col2:
        selected_intents = st.multiselect(
            "Filter by loan intent",
            options=sorted(cleaned_df["loan_intent"].unique()),
            default=sorted(cleaned_df["loan_intent"].unique()),
        )

    filtered = cleaned_df[
        cleaned_df["loan_grade"].isin(selected_grades)
        & cleaned_df["loan_intent"].isin(selected_intents)
    ]

    if filtered.empty:
        st.warning(
            "No loans match the current filters. Select at least one loan grade and loan intent.",
            title="Empty selection",
        )
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total loans", f"{len(filtered):,}")
        m2.metric("Total exposure", f"${filtered['loan_amnt'].sum():,.0f}")
        m3.metric("Default rate", f"{filtered['loan_status'].mean() * 100:.2f}%")
        m4.metric("Avg interest rate", f"{filtered['loan_int_rate'].mean():.2f}%")

        c1, c2 = st.columns(2)
        with c1:
            grade_agg = (
                filtered.groupby("loan_grade", as_index=False)
                .agg(
                    default_rate=("loan_status", lambda x: round(x.mean() * 100, 2)),
                    avg_int_rate=("loan_int_rate", lambda x: round(x.mean(), 2)),
                    loan_count=("loan_status", "count"),
                )
                .sort_values("loan_grade")
            )
            fig_grade = px.bar(
                grade_agg,
                x="loan_grade",
                y="default_rate",
                color="avg_int_rate",
                hover_data=["loan_count", "avg_int_rate"],
                labels={
                    "loan_grade": "Loan grade",
                    "default_rate": "Default rate (%)",
                    "avg_int_rate": "Avg rate (%)",
                },
                title="Default rate & pricing by loan grade",
                color_continuous_scale="Reds",
            )
            st.plotly_chart(
                fig_grade,
                width="stretch",
                alt="Default rates and average interest rates rise monotonically from lower-risk to higher-risk loan grades",
            )

        with c2:
            intent_agg = (
                filtered.groupby("loan_intent", as_index=False)
                .agg(
                    default_rate=("loan_status", lambda x: round(x.mean() * 100, 2)),
                    avg_loan=("loan_amnt", lambda x: round(x.mean(), 0)),
                    loan_count=("loan_status", "count"),
                )
                .sort_values("default_rate", ascending=True)
            )
            fig_intent = px.bar(
                intent_agg,
                x="default_rate",
                y="loan_intent",
                orientation="h",
                hover_data=["loan_count", "avg_loan"],
                labels={
                    "loan_intent": "Loan intent",
                    "default_rate": "Default rate (%)",
                },
                title="Default rate by loan intent",
            )
            st.plotly_chart(
                fig_intent,
                width="stretch",
                alt="Comparison of observed default rates across loan purposes",
            )

# ==============================================================================
# TAB 2: LEAK-FREE PROFIT CUTOFF SIMULATOR & SHAP EXPLAINABILITY
# ==============================================================================
with tab2:
    st.subheader("Underwriting policy simulator")
    st.caption(
        "Optimal PD cutoff* is selected strictly on out-of-fold validation predictions "
        "and evaluated once on the untouched holdout test set (no test-set peeking)."
    )

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        lgd = st.slider("Loss given default (LGD)", 0.20, 0.90, 0.60, 0.05)
    with s2:
        cost_of_funds = st.slider("Cost of funds (annual)", 0.00, 0.10, 0.00, 0.01, format="%.2f")
    with s3:
        term_years = st.slider("Effective loan term (years)", 0.5, 3.0, 1.0, 0.5)

    oof_star_cutoff, _ = select_optimal_cutoff(
        oof_df,
        lgd=lgd,
        term_years=term_years,
        cost_of_funds=cost_of_funds,
        objective="expected_profit",
    )
    curve_df = evaluate_cutoffs(
        preds_df,
        lgd=lgd,
        term_years=term_years,
        cost_of_funds=cost_of_funds,
    )
    naive_row = curve_df.loc[curve_df["pd_cutoff"] == 0.50].iloc[0]

    with s4:
        selected_cutoff = st.slider(
            "PD approval cutoff (approve if PD <= cutoff)",
            0.05,
            0.95,
            float(oof_star_cutoff),
            0.01,
        )

    sel_row = curve_df.loc[(curve_df["pd_cutoff"] - selected_cutoff).abs().idxmin()]
    profit_lift = sel_row["total_realized_profit"] - naive_row["total_realized_profit"]
    lift_sign = "+" if profit_lift >= 0 else "-"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Holdout realized profit",
        f"${sel_row['total_realized_profit']:,.0f}",
        delta=f"{lift_sign}${abs(profit_lift):,.0f} vs 0.50 cutoff",
    )
    k2.metric("Frozen OOF cutoff*", f"{oof_star_cutoff:.2f}")
    k3.metric("Approval rate", f"{sel_row['approval_rate_pct']:.1f}%")
    k4.metric("Approved default rate", f"{sel_row['approved_default_rate_pct']:.2f}%")

    fig_curve = go.Figure()
    fig_curve.add_trace(
        go.Scatter(
            x=curve_df["pd_cutoff"],
            y=curve_df["total_realized_profit"],
            mode="lines",
            name="Realized profit (holdout)",
            line={"width": 3},
        )
    )
    fig_curve.add_trace(
        go.Scatter(
            x=curve_df["pd_cutoff"],
            y=curve_df["total_expected_profit"],
            mode="lines",
            name="Expected profit (model)",
            line={"dash": "dot"},
        )
    )
    fig_curve.add_vline(
        x=0.50,
        line_dash="dash",
        line_color="gray",
        annotation_text="Naive (0.50)",
    )
    fig_curve.add_vline(
        x=oof_star_cutoff,
        line_dash="dot",
        line_color="#1f77b4",
        annotation_text=f"OOF cutoff* ({oof_star_cutoff:.2f})",
        annotation_position="top left",
    )
    fig_curve.add_vline(
        x=selected_cutoff,
        line_dash="solid",
        line_color="green",
        annotation_text=f"Selected ({selected_cutoff:.2f})",
        annotation_position="bottom right",
    )
    fig_curve.update_layout(
        title="Holdout portfolio profit vs. PD approval cutoff",
        xaxis_title="Probability of default (PD) cutoff",
        yaxis_title="Net profit ($)",
        hovermode="x unified",
    )
    st.plotly_chart(
        fig_curve,
        width="stretch",
        alt=(
            f"Holdout realized profit at frozen OOF cutoff {oof_star_cutoff:.2f} compared with "
            f"selected cutoff {selected_cutoff:.2f} and naive 0.50 cutoff"
        ),
    )

    st.divider()
    st.subheader("SHAP explainability & deterministic adverse-action codes")
    sh1, sh2 = st.columns(2)

    with sh1:
        top_shap = shap_summary_df.head(10).sort_values("mean_abs_shap", ascending=True)
        fig_shap_global = px.bar(
            top_shap,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            labels={"mean_abs_shap": "Mean |SHAP value|", "feature": "Feature"},
            title="Top 10 global default drivers",
        )
        st.plotly_chart(
            fig_shap_global,
            width="stretch",
            alt=f"Top global default risk drivers led by {top_shap.iloc[-1]['feature']}",
        )

    with sh2:
        borrower_idx = st.number_input(
            "Inspect individual borrower (sample index 0–999)",
            min_value=0,
            max_value=len(shap_sample_df) - 1,
            value=0,
            step=1,
        )
        row = shap_sample_df.iloc[int(borrower_idx)]
        is_declined = float(row["pd_prob"]) > selected_cutoff
        decision_label = "Declined (PD > cutoff)" if is_declined else "Approved (PD <= cutoff)"
        st.caption(
            f"Calibrated PD: **{row['pd_prob']:.2%}** | "
            f"Decision: **{decision_label}** | "
            f"Actual outcome: **{'Default' if row['actual_default'] == 1 else 'Paid'}**"
        )

        feat_cols = [c for c in shap_sample_df.columns if c not in ("pd_prob", "actual_default")]
        shap_map = {feat: float(row[feat]) for feat in feat_cols}
        local_df = pd.DataFrame(
            {"feature": feat_cols, "shap_value": [shap_map[f] for f in feat_cols]}
        )
        local_df["abs_val"] = local_df["shap_value"].abs()
        local_top = local_df.nlargest(8, "abs_val").sort_values("shap_value")
        local_top["direction"] = local_top["shap_value"].apply(
            lambda v: "Higher risk (+)" if v > 0 else "Lower risk (-)"
        )
        local_top["label"] = local_top["shap_value"].map(lambda v: f"{v:+.2f}")

        fig_local = px.bar(
            local_top,
            x="shap_value",
            y="feature",
            orientation="h",
            color="direction",
            pattern_shape="direction",
            text="label",
            color_discrete_map={
                "Higher risk (+)": "#EF553B",
                "Lower risk (-)": "#00CC96",
            },
            labels={
                "shap_value": "SHAP impact on log-odds",
                "feature": "Feature",
                "direction": "Risk direction",
            },
            title=f"Borrower #{int(borrower_idx)} top 8 risk drivers",
        )
        fig_local.update_traces(textposition="outside")
        fig_local.update_layout(legend_title_text="Impact on risk")
        st.plotly_chart(
            fig_local,
            width="stretch",
            alt=(
                f"Local SHAP explanation for borrower {int(borrower_idx)} showing "
                f"calibrated PD {row['pd_prob']:.2%} and top risk-increasing or risk-decreasing features"
            ),
        )

        if is_declined:
            reasons = get_adverse_action_reasons(shap_map, top_n=3)
            st.markdown("**Deterministic adverse-action notice (TreeSHAP — no LLM)**")
            if reasons:
                st.table(
                    pd.DataFrame(reasons)[["code", "feature", "shap_impact", "description"]],
                    alt="Top 3 deterministic adverse-action reason codes for declined borrower",
                )
            else:
                st.info("No positive log-odds risk factors emitted for this record.")

# ==============================================================================
# TAB 3: GENAI RISK ANALYST (AST-GUARDED TEXT-TO-SQL + GROUNDING CHECK)
# ==============================================================================
with tab3:
    st.subheader("Ask the portfolio in plain English")
    st.caption(
        "AST-validated read-only DuckDB SQL (`sqlglot`, allowlisted `loans_cleaned`, enforced `LIMIT`), "
        "raw results shown above the memo, numeric grounding check, and JSONL audit logging."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    sample_questions = [
        "Which loan intent has the highest default rate above 15% interest?",
        "Compare default rates and average loan amounts across income bands.",
        "What is the default rate for borrowers with a prior default on file by home ownership?",
    ]

    q_cols = st.columns(len(sample_questions))
    clicked_prompt = None
    for idx, q_text in enumerate(sample_questions):
        if q_cols[idx].button(q_text, key=f"sample_q_{idx}", width="stretch"):
            clicked_prompt = q_text

    def _render_assistant_payload(payload: dict) -> None:
        if payload.get("sql"):
            st.markdown("**Executed SQL (AST-validated, read-only)**")
            st.code(payload["sql"], language="sql")
        if "data" in payload and isinstance(payload["data"], pd.DataFrame) and not payload["data"].empty:
            st.markdown("**Raw query result**")
            st.dataframe(
                payload["data"],
                width="stretch",
                alt="DuckDB query results supporting the executive risk memo",
            )
        grounding = payload.get("grounding")
        if grounding is not None:
            if grounding["grounded"]:
                st.success(
                    f"All {len(grounding['checked_tokens'])} currency/percentage figures verified against SQL output.",
                    title="Numeric grounding passed",
                )
            else:
                st.warning(
                    f"Flagged ungrounded figures not matched in SQL output: {', '.join(grounding['ungrounded_tokens'])}",
                    title="Human review required — ungrounded numbers",
                )
        st.markdown("**Executive risk memo**")
        st.markdown(payload["content"])
        if payload.get("model_used"):
            st.caption(f"Model: `{payload['model_used']}` • Logged to `logs/genai_audit.jsonl`")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and "sql" in msg:
                _render_assistant_payload(msg)
            else:
                st.markdown(msg["content"])

    user_prompt = st.chat_input("Ask a credit risk question...") or clicked_prompt

    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with (
            st.chat_message("assistant"),
            st.spinner("Validating SQL, querying DuckDB, and checking grounding..."),
        ):
            try:
                result = ask_portfolio(user_prompt, model=ACTIVE_GEMINI_MODEL)
                assistant_payload = {
                    "role": "assistant",
                    "content": result["summary"],
                    "sql": result["sql"],
                    "data": result["data"],
                    "grounding": result["grounding"],
                    "model_used": result["model_used"],
                }
                _render_assistant_payload(assistant_payload)
                st.session_state.messages.append(assistant_payload)
            except Exception as exc:  # noqa: BLE001
                err_msg = f"Request blocked or failed: {exc}"
                st.error(err_msg, title="Query not executed")
                st.session_state.messages.append({"role": "assistant", "content": err_msg})

# ==============================================================================
# TAB 4: MODEL GOVERNANCE, ABLATION, SENSITIVITY & FAIRNESS
# ==============================================================================
with tab4:
    st.subheader("Leakage ablation: full vs. application-only PD model")
    st.caption(
        "Tests lender-score circularity by removing post-underwriting `loan_grade` and "
        "`loan_int_rate` on the exact same 80/20 stratified split and 5-fold OOF Platt calibration."
    )
    ablation_df = pd.DataFrame(ablation_data["models"])
    st.dataframe(
        ablation_df[
            [
                "variant",
                "n_raw_features",
                "roc_auc",
                "gini",
                "pr_auc",
                "ks_statistic",
                "brier_raw",
                "brier_calibrated",
                "ece_raw",
                "ece_calibrated",
            ]
        ],
        width="stretch",
        alt="Comparison of full model vs application-only model excluding loan grade and interest rate",
    )
    st.caption(
        f"ROC-AUC delta from `loan_grade` & `loan_int_rate`: "
        f"**+{ablation_data['auc_delta_full_minus_app_only']:.4f}** "
        f"(Gini delta: **+{ablation_data['gini_delta_full_minus_app_only']:.4f}**)."
    )

    st.divider()
    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Calibration & gain/lift by PD decile")
        st.dataframe(
            deciles_df,
            width="stretch",
            alt="Holdout decile calibration table comparing predicted PD against actual default rate and cumulative gain",
        )
    with g2:
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=deciles_df["decile"],
                y=deciles_df["actual_default_rate_pct"],
                mode="lines+markers",
                name="Actual default rate (%)",
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=deciles_df["decile"],
                y=deciles_df["mean_pred_pd_pct"],
                mode="lines+markers",
                name="Mean predicted PD (%)",
                line={"dash": "dot"},
            )
        )
        fig_cal.update_layout(
            title="Predicted PD vs. actual default rate (decile 1 = riskiest)",
            xaxis_title="PD decile",
            yaxis_title="Rate (%)",
            hovermode="x unified",
        )
        st.plotly_chart(
            fig_cal,
            width="stretch",
            alt="Platt-calibrated predicted PDs closely track observed default rates across all ten risk deciles",
        )

    st.divider()
    st.subheader("Sensitivity grid: LGD × cost of funds")
    st.caption(
        "Each row selects `cutoff*` strictly on OOF predictions and evaluates realized profit lift "
        "once on the untouched holdout test set (term = 1.0 year)."
    )
    st.dataframe(
        sensitivity_df,
        width="stretch",
        alt="Holdout profit lift across combinations of LGD and cost of funds using OOF-selected cutoffs",
    )

    st.divider()
    st.subheader(
        f"Fairness audit (at frozen OOF cutoff* PD <= {opt_summary['oof_selected_expected_cutoff']:.2f})"
    )
    st.dataframe(
        fairness_df,
        width="stretch",
        alt="Demographic parity and equalized odds audit across age bands, income quartiles, and home ownership",
    )
    st.caption(
        "Full inventory, Risk Tier (High — Credit Underwriting), dataset limitations, "
        "human-in-the-loop override & kill-switch policy are documented in `MODEL_CARD.md`."
    )
