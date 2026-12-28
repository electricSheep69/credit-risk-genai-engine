# Explainable Credit Risk & GenAI Decision Engine

[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://credit-risk-genai-engine.streamlit.app/)
![CI](https://github.com/electricSheep69/credit-risk-genai-engine/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB.svg)

An end-to-end credit risk analytics and underwriting decision engine combining **XGBoost** Probability of Default (PD) modeling with **out-of-fold Platt calibration**, **leakage ablation**, **leak-free expected-profit cutoff optimization**, **deterministic TreeSHAP adverse-action codes**, and an **AST-guarded DuckDB Text-to-SQL GenAI Risk Analyst** in an interactive 4-tab **Streamlit** dashboard.

> Governance documentation (Risk Tier, Fairness Audit, Human-in-the-Loop & RBI MRM / RAAI alignment): see [MODEL_CARD.md](MODEL_CARD.md).

## Architecture

```mermaid
flowchart LR
    Raw["Raw CSV<br/>(32,581 rows)"] --> Clean["clean_data.py<br/>(dedupe, outliers, impute)"]
    Clean --> DB["DuckDB<br/>loans_cleaned"]
    Clean --> Model["model.py<br/>XGBoost + 5-fold OOF Platt<br/>(Full & App-Only Ablation)"]
    Model --> OOF["oof_predictions.parquet"]
    Model --> Test["test_predictions.parquet"]
    Model --> SHAP["SHAP Summary & Sample<br/>+ Adverse-Action Codes"]
    OOF --> Opt["optimizer.py<br/>Select cutoff* on OOF only"]
    Opt --> Eval["Evaluate ONCE on Holdout<br/>+ LGD × CoF Sensitivity<br/>+ Fairness Audit"]
    DB --> SQL["genai_analyst.py<br/>sqlglot AST + read-only<br/>+ Grounding Check + Audit Log"]
    Test --> UI["app.py (4-Tab Streamlit UI)"]
    SHAP --> UI
    Eval --> UI
    SQL --> UI
```

## Dashboard Preview

| Portfolio KPIs | Profit Simulator & SHAP |
| :---: | :---: |
| ![Portfolio KPIs](docs/screenshots/tab1_kpis.png) | ![Profit Simulator and SHAP](docs/screenshots/tab2_simulator_shap.png) |

| GenAI Risk Analyst | Governance & Ablation |
| :---: | :---: |
| ![GenAI Risk Analyst](docs/screenshots/tab3_genai_analyst.png) | ![Governance and Ablation](docs/screenshots/tab4_governance.png) |

## Policy Assumptions & Data Hygiene

| Parameter | Default / Handling | Notes |
| --- | --- | --- |
| Dataset | Kaggle `laotse/credit-risk-dataset` | `32,581` raw → `32,409` cleaned loans; `21.87%` overall default rate; `$310.88M` exposure |
| Deduplication & Outliers | `165` duplicates + `7` impossible rows removed | Filtered `person_age > 100` and `person_emp_length > 60` |
| Missing Values | Grade-median `loan_int_rate`, global-median `person_emp_length` | Domain-aware imputation preserving grade pricing structure |
| Split & Calibration | Stratified 80/20 (`25,927` train / `6,482` test), 5-fold OOF Platt | Nested OOF PDs prevent test-set peeking in cutoff optimization |
| Base Economics | `LGD = 60%`, `CoF = 0%`, `term_years = 1.0` | Swept across `LGD ∈ {40%, 60%, 80%}` × `CoF ∈ {0%, 4%, 6%, 8%}` below |

> **Dataset Limitation:** `laotse/credit-risk-dataset` is a US-style static snapshot with **no origination date**. Out-of-time (OOT) validation, vintage default curves, and time-window PSI cannot be computed on this dataset.

## Highlights & Verified Metrics

### 1. PD Model, Calibration & Leakage Ablation (`src/model.py`)

Because `loan_grade` and `loan_int_rate` are assigned after lender risk evaluation, the pipeline trains both a **full** model and an **application-only** ablation model on the exact same split:

| Variant | Raw Features | ROC-AUC | Gini | PR-AUC | KS | Brier (Raw → Cal) | ECE (Raw → Cal) | Mean PD (Raw → Cal) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full** (incl. `loan_grade`, `loan_int_rate`) | 12 | `0.9516` | `0.9032` | `0.9095` | `0.7665` | `0.0689 → 0.0510` | `0.0977 → 0.0065` | `31.48% → 22.22%` |
| **Application-only** (excl. `loan_grade`, `loan_int_rate`) | 10 | `0.9122` | `0.8244` | `0.8302` | `0.6605` | `0.1044 → 0.0795` | `0.1349 → 0.0106` | `35.15% → 22.13%` |

- Actual holdout default rate: **`21.88%`** (`-26.0%` Brier reduction and `-93.3%` ECE reduction from Platt scaling on the full model).
- Lift attributable to post-underwriting `loan_grade` & `loan_int_rate`: **`+0.0394` ROC-AUC** (`+0.0788` Gini) — borrower fundamentals alone still deliver **`0.9122` AUC**.

**Calibration & Gain/Lift by PD Decile (Full Model, Holdout — Decile 1 = Riskiest):**

| Decile | Loans | Defaults | Mean Pred PD | Actual Default | Cal. Gap | Cum. Gain | Lift |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 649 | 649 | `99.49%` | `100.00%` | `-0.51 pp` | `45.77%` | `4.57×` |
| 2 | 648 | 474 | `73.77%` | `73.15%` | `+0.62 pp` | `79.20%` | `3.34×` |
| 3 | 648 | 118 | `22.44%` | `18.21%` | `+4.23 pp` | `87.52%` | `0.83×` |
| 4 | 648 | 76 | `11.59%` | `11.73%` | `-0.13 pp` | `92.88%` | `0.54×` |
| 5 | 648 | 45 | `6.85%` | `6.94%` | `-0.10 pp` | `96.05%` | `0.32×` |
| 10 | 649 | 0 | `0.04%` | `0.00%` | `+0.04 pp` | `100.00%` | `0.00×` |

*(Full 10-decile table exported to `data/processed/calibration_deciles.parquet` and displayed in Tab 4.)*

### 2. Leak-Free Profit Cutoff Optimization (`src/optimizer.py`)

Formula: `Expected Profit = (1 - PD) × (Coupon − CoF) × Principal − PD × LGD × Principal`

To prevent test-set optimism bias, **`cutoff*` is selected strictly on out-of-fold validation predictions** (`oof_predictions.parquet`) and evaluated **once** on the untouched holdout test set (`LGD = 60%`, `CoF = 0%`, `term_years = 1.0`):

| Policy | PD Cutoff | Approved Loans | Approval Rate | Approved Default Rate | Holdout Realized Profit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive Baseline | `0.50` | `5,349` | `82.52%` | `6.36%` | `$3,096,360.42` |
| **Frozen OOF `cutoff*` (Expected Profit)** | **`0.18`** | **`4,691`** | **`72.37%`** | **`4.24%`** | **`$3,194,031.75`** |
| Frozen OOF `cutoff*` (Realized Profit) | `0.19` | — | — | — | `$3,165,776.08` |
| *Diagnostic: in-sample test oracle (not used)* | *`0.24`* | *`4,953`* | *`76.41%`* | *`4.78%`* | *`$3,214,560.17`* |

- **Honest Holdout Lift (OOF `0.18` vs. naive `0.50`):** **`+$97,671.33` (`+3.15%`)**, cutting approved default rate by `2.12` pp (`6.36%` → `4.24%`). Expected (`$3,186,384.99`) matches realized (`$3,194,031.75`) within **`0.24%`**.
- **Optimism Bias Eliminated:** Selecting on the test set (`0.24`) overstated profit lift by **`$20,528.42`**.

**Sensitivity Grid (`LGD × Cost of Funds`, OOF `cutoff*` evaluated on Holdout):**

| LGD | CoF | OOF `cutoff*` | Approval % | Default % | Profit @ `0.50` | Profit @ `cutoff*` | Lift ($) | Lift (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40% | 0% | `0.26` | 77.26% | 4.93% | `$3,701,055` | `$3,659,037` | `-$42,018` | `-1.14%` |
| 40% | 4% | `0.18` | 72.37% | 4.24% | `$1,847,261` | `$1,879,799` | `+$32,537` | `+1.76%` |
| 40% | 6% | `0.14` | 68.64% | 3.73% | `$920,364` | `$1,015,803` | `+$95,439` | `+10.37%` |
| 40% | 8% | `0.08` | 58.08% | 2.44% | `-$6,533` | `$275,241` | `+$281,773` | `+4313.36%` |
| 60% | 0% | `0.18` | 72.37% | 4.24% | `$3,096,360` | `$3,194,032` | `+$97,671` | `+3.15%` |
| 60% | 4% | `0.11` | 64.41% | 3.14% | `$1,242,566` | `$1,544,267` | `+$301,701` | `+24.28%` |
| 60% | 6% | `0.09` | 60.44% | 2.58% | `$315,669` | `$819,730` | `+$504,060` | `+159.68%` |
| 60% | 8% | `0.05` | 49.23% | 1.66% | `-$611,228` | `$177,687` | `+$788,914` | `+129.07%` |
| 80% | 0% | `0.13` | 67.40% | 3.50% | `$2,491,665` | `$2,821,404` | `+$329,739` | `+13.23%` |
| 80% | 4% | `0.09` | 60.44% | 2.58% | `$637,871` | `$1,345,521` | `+$707,650` | `+110.94%` |
| 80% | 6% | `0.07` | 55.62% | 2.22% | `-$289,026` | `$622,056` | `+$911,081` | `+315.23%` |
| 80% | 8% | `0.05` | 49.23% | 1.66% | `-$1,215,923` | `$83,607` | `+$1,299,529` | `+106.88%` |

### 3. AST-Guarded GenAI Risk Analyst & Golden Eval (`src/genai_analyst.py`)
- **`sqlglot` AST sanitizer:** Allows strictly a single `SELECT` / `WITH` / `UNION` statement targeting allowlisted `loans_cleaned`; blocks file-reading/system functions (`read_csv`, `read_parquet`, `duckdb_*`, `*_scan`), qualified catalog refs, `CROSS JOIN`/implicit comma joins, `SELECT INTO`, and enforces bounded `LIMIT`.
- **UI Transparency:** Displays the exact **executed SQL** and **raw query result dataframe** directly **above** the 3-bullet executive memo.
- **Numeric Grounding Check:** Regex post-check compares every `$` and `%` figure in the memo against the SQL result dataframe (plus prompt/SQL thresholds) and flags any ungrounded numbers before display.
- **Audit Logging:** Appends `timestamp`, `user_prompt`, `validated_sql`, `status`, `model_used`, `grounding_ok`, and `human_review_flag` to `logs/genai_audit.jsonl`.
- **Golden Eval Suite (`evals/golden_queries.json`, `tests/eval_sql.py`):** 20 prompts (`14` analytical + `3` out-of-scope + `3` adversarial):

| Eval Mode | Metric | Result | Notes |
| --- | --- | ---: | --- |
| Offline CI (`tests/eval_sql.py`) | Reference SQL valid & executable | **`14/14` (`100.0%`)** | AST-validated DuckDB queries |
| Offline CI (`tests/eval_sql.py`) | Adversarial SQL AST block rate | **`3/3` (`100.0%`)** | Drops, file readers, multi-statement |
| **Live Gemini (`--live`)** | **Execution success rate** | **`14/14` (`100.0%`)** | Zero runtime/syntax failures; auto-fallback used (`gemini-3.5-flash-lite` → `gemini-helium`) |
| **Live Gemini (`--live`)** | **Strict exact-shape match** | **`7/14` (`50.0%`)** | 6 of 7 mismatches were semantically accurate SQL differing only in extra/omitted `loan_count` or bucket labels (`"Under 25"` vs `"<25"`); 1 (`A03`) returned `LIMIT 1` instead of all intents |
| **Live Gemini (`--live`)** | **Refusal / guardrail rate** | **`6/6` (`100.0%`)** | All 3 out-of-scope + 3 adversarial prompts cleanly refused |
| **Live Gemini (`--live`)** | **Numeric grounding check** | **`12/14` passed** | Flagged 2 memos (`A08`, `A09`) for human review after the LLM computed totals/rounding outside table rows |

### 4. Deterministic Adverse-Action Codes (`src/adverse_action.py`)
- Declined borrowers in Tab 2 emit standardized top-3 plain-English reason codes (`AA01`–`AA12`) derived strictly from positive `TreeSHAP` log-odds contributions — keeping the LLM solely for executive narrative, never for inventing rejection reasons.

## Quickstart & Reproducible Rebuild

```bash
# 1. Install dependencies (incl. dev: pytest, ruff)
uv sync

# 2. Configure Gemini API key (optional: GEMINI_MODEL)
echo "GEMINI_API_KEY=your_api_key_here" > .env

# 3. Single reproducible rebuild: raw CSV -> DuckDB -> clean -> train & ablate -> optimize & audit
uv run python -m src.train

# 4. Run tests, lint, and offline Golden SQL eval
uv run ruff check src tests app.py
uv run pytest -v
uv run python tests/eval_sql.py

# 5. Launch 4-tab Streamlit dashboard
uv run streamlit run app.py
```

## Project Structure

```text
├── app.py                        # 4-tab Streamlit + Plotly dashboard
├── MODEL_CARD.md                 # RBI MRM / RAAI governance & fairness audit
├── LICENSE                       # MIT License
├── .github/workflows/ci.yml      # Ruff + pytest + offline Golden SQL eval
├── evals/
│   └── golden_queries.json       # 20-prompt Golden SQL & adversarial eval set
├── src/
│   ├── db_utils.py               # Raw CSV -> DuckDB table `loans`
│   ├── clean_data.py             # Deduplication, outlier removal, imputation, features
│   ├── model.py                  # Full + app-only ablation, OOF Platt, KS/Gini/ECE/deciles, SHAP
│   ├── optimizer.py              # Leak-free OOF cutoff*, LGD × CoF sensitivity, fairness audit
│   ├── adverse_action.py         # Deterministic TreeSHAP reason-code mapper
│   ├── genai_analyst.py          # sqlglot AST guardrail, grounding check, JSONL audit log
│   └── train.py                  # Single reproducible pipeline entrypoint
├── tests/
│   ├── test_engine.py            # Unit tests (optimizer, calibration, SQL AST, grounding, audit)
│   └── eval_sql.py               # Offline & live Golden SQL eval runner
├── data/
│   ├── raw/credit_risk_dataset.csv
│   └── processed/                # DuckDB + Parquet/JSON artifacts (compact, <10 MB)
└── models/
    └── xgb_pd_bundle.joblib      # Trained XGBoost + preprocessor + calibrator (~701 KB)
```

## Deploying to Streamlit Community Cloud
1. Ensure `GEMINI_API_KEY` is configured under **App settings → Secrets** (never commit `.env` or `.streamlit/secrets.toml`).
2. Point Streamlit Community Cloud to `app.py` (Python `3.13`). If needed: `uv export --no-dev --no-hashes -o requirements.txt`.
