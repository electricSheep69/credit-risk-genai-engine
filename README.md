# Explainable Credit Risk & GenAI Decision Engine

An end-to-end credit risk analytics and underwriting decision engine combining **XGBoost** Probability of Default (PD) modeling, **SHAP** explainability, **Expected Profit cutoff optimization**, and a **DuckDB Text-to-SQL GenAI Risk Analyst** in an interactive **Streamlit** dashboard.

## Highlights & Verified Metrics

Dataset: Kaggle `laotse/credit-risk-dataset` (`32,581` raw rows → `32,409` cleaned loans; `21.87%` overall default rate; `$310.88M` total exposure; `11.02%` average interest rate).

### 1. Probability of Default (PD) Model (`src/model.py`)
- Stratified 80/20 split (`25,927` train / `6,482` holdout test)
- `ColumnTransformer` + `OneHotEncoder` + `XGBClassifier` (`scale_pos_weight` for class imbalance)
- **Out-of-fold Platt (sigmoid) calibration** (`5`-fold `StratifiedKFold`) corrects the upward probability shift from `scale_pos_weight` without changing rank ordering:
  - **Test ROC-AUC:** `0.9516`
  - **Test PR-AUC:** `0.9095`
  - **Brier Score:** `0.0689` (raw) → **`0.0510`** (Platt-calibrated; `-26.0%`)
  - **Mean Predicted PD:** `31.48%` (raw) → **`22.22%`** (calibrated, vs. actual holdout default rate `21.88%`)

**Top 5 Global Risk Drivers (Mean `|SHAP|`):**
| Feature | Mean `\|SHAP\|` |
| --- | ---: |
| `person_income` | `0.6923` |
| `loan_to_income_calc` | `0.6851` |
| `loan_int_rate` | `0.6707` |
| `person_home_ownership_OWN` | `0.3574` |
| `person_home_ownership_RENT` | `0.3080` |

### 2. Profit Cutoff Optimization (`src/optimizer.py`)
Formula: `Expected Profit = (1 - PD) × Interest Revenue − PD × LGD × Loan Amount`

Holdout test results at default policy assumptions (`LGD = 60%`, `term_years = 1.0`):

| Policy | PD Cutoff | Approved Loans | Approval Rate | Approved Default Rate | Realized Profit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive Baseline | `0.50` | `5,349` | `82.52%` | `6.36%` | `$3,096,360.42` |
| **Optimal (Realized Profit)** | **`0.24`** | **`4,953`** | **`76.41%`** | **`4.78%`** | **`$3,214,560.17`** |
| Optimal (Expected Profit) | `0.17` | `4,641` | `71.60%` | `4.05%` | `$3,197,669.22` |

- **Realized Net Profit Lift vs. `0.50` cutoff:** **`+$118,199.75` (`+3.82%`)**, cutting the approved default rate by `1.58` percentage points (`6.36%` → `4.78%`).
- **Expected vs. Realized Alignment:** At the model-optimal expected cutoff (`0.17`), expected profit (`$3,187,812.78`) closely matches realized holdout profit (`$3,197,669.22` — within `0.3%`), showing the value of Platt calibration before profit optimization.

### 3. GenAI Risk Analyst (`src/genai_analyst.py`)
- Introspects the read-only DuckDB `loans_cleaned` schema to ground Text-to-SQL generation.
- Enforces single-statement, read-only `SELECT` / `WITH` queries via regex guardrails.
- Uses automatic retry with backoff and fallback across live Gemini models (`gemini-3.5-flash-lite` → `gemini-helium` → `gemini-3.8-flash`), configurable via `GEMINI_MODEL`.
- Produces the generated SQL, tabular query results, and a 3-bullet executive risk memo.

## Project Structure
```text
├── app.py                     # 3-tab Streamlit + Plotly dashboard
├── data/
│   ├── raw/                   # credit_risk_dataset.csv
│   └── processed/             # portfolio.db, cleaned/preds/SHAP/cutoff parquet files
├── models/
│   └── xgb_pd_bundle.joblib   # Trained XGBoost model + preprocessor bundle
├── src/
│   ├── db_utils.py            # Loads raw CSV into DuckDB table `loans`
│   ├── clean_data.py          # Deduplication, outlier removal, imputation, feature engineering
│   ├── model.py               # XGBoost training, evaluation, and SHAP exports
│   ├── optimizer.py           # Expected/realized profit sweep across PD cutoffs (0.05–0.95)
│   └── genai_analyst.py       # Read-only DuckDB Text-to-SQL + executive risk summary
├── pyproject.toml
└── uv.lock
```

## Quickstart (Local)
```bash
# 1. Sync environment & dependencies via uv
uv sync

# 2. Configure API key in .env (optional: set GEMINI_MODEL)
echo "GEMINI_API_KEY=your_api_key_here" > .env

# 3. Place credit_risk_dataset.csv in data/raw/ and run the pipeline
uv run python src/db_utils.py
uv run python src/clean_data.py
uv run python src/model.py
uv run python src/optimizer.py

# 4. Launch dashboard
uv run streamlit run app.py
```

## Deploying to Streamlit Community Cloud
1. Commit and push the repository to GitHub (ensure `.env` and `.streamlit/secrets.toml` remain gitignored).
2. Confirm `data/processed/portfolio.db`, `data/processed/*.parquet`, and `models/xgb_pd_bundle.joblib` are included in the repo (or generated during setup), since `app.py` reads them directly.
3. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to `app.py` (Python `3.13`). If your deployment runner expects `requirements.txt` instead of `pyproject.toml`/`uv.lock`, generate one with:
   ```bash
   uv export --no-dev --no-hashes -o requirements.txt
   ```
4. Under **App settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_api_key_here"
   # Optional:
   # GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
