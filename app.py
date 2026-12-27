from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.genai_analyst import ask_portfolio
from src.optimizer import evaluate_cutoffs

st.set_page_config(
    page_title="Credit Risk & GenAI Decision Engine",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cleaned = pd.read_parquet(DATA_DIR / "cleaned.parquet")
    preds = pd.read_parquet(DATA_DIR / "test_predictions.parquet")
    shap_summary = pd.read_parquet(DATA_DIR / "shap_summary.parquet")
    shap_sample = pd.read_parquet(DATA_DIR / "shap_values_sample.parquet")
    return cleaned, preds, shap_summary, shap_sample


st.title("Explainable Credit Risk & GenAI Decision Engine")
st.caption("XGBoost Probability of Default • SHAP Explainability • Expected Profit Optimization • DuckDB Text-to-SQL")

try:
    cleaned_df, preds_df, shap_summary_df, shap_sample_df = load_data()
except FileNotFoundError as e:
    st.error(
        f"Missing processed data files ({e}). Run `src/clean_data.py` and `src/model.py` first."
    )
    st.stop()

tab1, tab2, tab3 = st.tabs(
    [
        "1. Portfolio KPIs",
        "2. Profit Cutoff Simulator & SHAP",
        "3. GenAI Risk Analyst",
    ]
)

# ==============================================================================
# TAB 1: PORTFOLIO KPIs
# ==============================================================================
with tab1:
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        selected_grades = st.multiselect(
            "Filter by Loan Grade",
            options=sorted(cleaned_df["loan_grade"].unique()),
            default=sorted(cleaned_df["loan_grade"].unique()),
        )
    with f_col2:
        selected_intents = st.multiselect(
            "Filter by Loan Intent",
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
        m1.metric("Total Loans", f"{len(filtered):,}")
        m2.metric("Total Exposure", f"${filtered['loan_amnt'].sum():,.0f}")
        m3.metric("Default Rate", f"{filtered['loan_status'].mean() * 100:.2f}%")
        m4.metric("Avg Interest Rate", f"{filtered['loan_int_rate'].mean():.2f}%")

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
                    "loan_grade": "Loan Grade",
                    "default_rate": "Default Rate (%)",
                    "avg_int_rate": "Avg Rate (%)",
                },
                title="Default Rate & Pricing by Loan Grade",
                color_continuous_scale="Reds",
            )
            st.plotly_chart(
                fig_grade,
                width="stretch",
                alt="Default rates and average interest rates rise across loan grades from lowest risk to highest risk",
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
                    "loan_intent": "Loan Intent",
                    "default_rate": "Default Rate (%)",
                },
                title="Default Rate by Loan Intent",
            )
            st.plotly_chart(
                fig_intent,
                width="stretch",
                alt="Comparison of observed default rates across loan purposes",
            )

# ==============================================================================
# TAB 2: INTERACTIVE PROFIT CUTOFF SIMULATOR & SHAP DRIVERS
# ==============================================================================
with tab2:
    st.subheader("Underwriting Policy Simulator")
    s1, s2, s3 = st.columns(3)
    with s1:
        lgd = st.slider("Loss Given Default (LGD)", 0.20, 0.90, 0.60, 0.05)
    with s2:
        term_years = st.slider("Effective Loan Term (Years)", 0.5, 3.0, 1.0, 0.5)

    curve_df = evaluate_cutoffs(preds_df, lgd=lgd, term_years=term_years)
    best_row = curve_df.loc[curve_df["total_realized_profit"].idxmax()]
    naive_row = curve_df.loc[curve_df["pd_cutoff"] == 0.50].iloc[0]

    with s3:
        selected_cutoff = st.slider(
            "PD Approval Cutoff (Approve if PD <= Cutoff)",
            0.05,
            0.95,
            float(best_row["pd_cutoff"]),
            0.01,
        )

    sel_row = curve_df.loc[
        (curve_df["pd_cutoff"] - selected_cutoff).abs().idxmin()
    ]
    profit_lift = sel_row["total_realized_profit"] - naive_row["total_realized_profit"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Realized Portfolio Profit",
        f"${sel_row['total_realized_profit']:,.0f}",
        delta=f"${profit_lift:,.0f} vs 0.50 cutoff",
    )
    k2.metric("Optimal PD Cutoff", f"{best_row['pd_cutoff']:.2f}")
    k3.metric("Approval Rate", f"{sel_row['approval_rate_pct']:.1f}%")
    k4.metric("Approved Default Rate", f"{sel_row['approved_default_rate_pct']:.2f}%")

    fig_curve = go.Figure()
    fig_curve.add_trace(
        go.Scatter(
            x=curve_df["pd_cutoff"],
            y=curve_df["total_realized_profit"],
            mode="lines",
            name="Realized Profit (Holdout)",
            line=dict(width=3),
        )
    )
    fig_curve.add_trace(
        go.Scatter(
            x=curve_df["pd_cutoff"],
            y=curve_df["total_expected_profit"],
            mode="lines",
            name="Expected Profit (Model)",
            line=dict(dash="dot"),
        )
    )
    fig_curve.add_vline(
        x=0.50,
        line_dash="dash",
        line_color="gray",
        annotation_text="Naive (0.50)",
    )
    fig_curve.add_vline(
        x=selected_cutoff,
        line_dash="solid",
        line_color="green",
        annotation_text=f"Selected ({selected_cutoff:.2f})",
    )
    fig_curve.update_layout(
        title="Portfolio Profit vs. PD Approval Cutoff",
        xaxis_title="Probability of Default (PD) Cutoff",
        yaxis_title="Net Profit ($)",
        hovermode="x unified",
    )
    st.plotly_chart(
        fig_curve,
        width="stretch",
        alt=(
            f"Realized profit peaks at PD cutoff {best_row['pd_cutoff']:.2f} "
            f"(${best_row['total_realized_profit']:,.0f}), compared with the naive 0.50 cutoff "
            f"(${naive_row['total_realized_profit']:,.0f})"
        ),
    )

    st.divider()
    st.subheader("SHAP Explainability")
    sh1, sh2 = st.columns(2)

    with sh1:
        top_shap = shap_summary_df.head(10).sort_values("mean_abs_shap", ascending=True)
        fig_shap_global = px.bar(
            top_shap,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            labels={"mean_abs_shap": "Mean |SHAP Value|", "feature": "Feature"},
            title="Top 10 Global Default Drivers",
        )
        st.plotly_chart(
            fig_shap_global,
            width="stretch",
            alt=f"Top global drivers of default risk led by {top_shap.iloc[-1]['feature']}",
        )

    with sh2:
        borrower_idx = st.number_input(
            "Inspect Individual Borrower (Sample Index 0–999)",
            min_value=0,
            max_value=len(shap_sample_df) - 1,
            value=0,
            step=1,
        )
        row = shap_sample_df.iloc[int(borrower_idx)]
        st.caption(
            f"Calibrated PD: **{row['pd_prob']:.2%}** | "
            f"Actual Outcome: **{'Default' if row['actual_default'] == 1 else 'Paid'}**"
        )

        feat_cols = [c for c in shap_sample_df.columns if c not in ("pd_prob", "actual_default")]
        local_df = pd.DataFrame(
            {"feature": feat_cols, "shap_value": row[feat_cols].values.astype(float)}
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
                "shap_value": "SHAP Impact on Log-Odds",
                "feature": "Feature",
                "direction": "Risk Direction",
            },
            title=f"Borrower #{int(borrower_idx)} Top 8 Risk Drivers",
        )
        fig_local.update_traces(textposition="outside")
        fig_local.update_layout(legend_title_text="Impact on Risk")
        st.plotly_chart(
            fig_local,
            width="stretch",
            alt=(
                f"Local SHAP explanation for borrower {int(borrower_idx)} "
                f"showing predicted PD {row['pd_prob']:.2%} and largest risk-increasing or risk-decreasing features"
            ),
        )

# ==============================================================================
# TAB 3: GENAI RISK ANALYST CHAT (TEXT-TO-SQL)
# ==============================================================================
with tab3:
    st.subheader("Ask the Portfolio in Plain English")
    st.caption("Translates your question into read-only DuckDB SQL and writes an executive risk memo.")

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
        if q_cols[idx].button(q_text, width="stretch"):
            clicked_prompt = q_text

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sql" in msg:
                with st.expander("View Generated SQL"):
                    st.code(msg["sql"], language="sql")
            if "data" in msg and not msg["data"].empty:
                st.dataframe(
                    msg["data"],
                    width="stretch",
                    alt="DuckDB query results supporting the executive risk summary",
                )

    user_prompt = st.chat_input("Ask a credit risk question...") or clicked_prompt

    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Generating SQL and querying DuckDB..."):
                try:
                    result = ask_portfolio(user_prompt)
                    st.markdown(result["summary"])
                    with st.expander("View Generated SQL"):
                        st.code(result["sql"], language="sql")
                    if not result["data"].empty:
                        st.dataframe(
                            result["data"],
                            width="stretch",
                            alt="DuckDB query results for the latest portfolio question",
                        )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": result["summary"],
                            "sql": result["sql"],
                            "data": result["data"],
                        }
                    )
                except Exception as exc:
                    err_msg = f"Query failed: {exc}"
                    st.error(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})