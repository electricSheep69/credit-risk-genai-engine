# Model Card — Credit Risk PD & GenAI Decision Engine

*Aligned with late-2026 Indian regulatory expectations (RBI Guidance on Model Risk Management, Dec 3, 2026, and RBI voluntary Guidance on Responsible Adoption of Artificial Intelligence / FREE-AI principles, Dec 10, 2026) as a portfolio-ready governance artifact.*

## 1. Model Inventory & Governance Metadata

| Field | Value |
| --- | --- |
| **Model Inventory ID** | `CR-PD-XGB-001` |
| **Model Version** | `1.1.0` (Platt-calibrated + leak-free OOF cutoff) |
| **Risk Tier** | **High** (Credit Underwriting & Portfolio Decision Support) |
| **Model Owner** | Pankaj Singh (`me_pankaj@live.in`) |
| **Primary Algorithm** | `XGBClassifier` + 5-fold out-of-fold Platt (sigmoid) calibration |
| **Explainability Layer** | Deterministic `TreeSHAP` adverse-action codes (no LLM used for decline reasons) |
| **GenAI Companion** | AST-validated (`sqlglot`) read-only DuckDB Text-to-SQL analyst with numeric grounding check & JSONL audit log |
| **Status** | Portfolio / Demonstration (Not approved for live production lending) |
| **Reproducible Build** | `uv run python -m src.train` |

## 2. Intended vs. Prohibited Uses

**Intended uses:**
- Educational/analytical demonstration of calibrated PD estimation, expected-profit cutoff optimization, and explainable risk analytics.
- Interactive what-if policy simulation across LGD, cost of funds, and loan term assumptions.
- Read-only natural-language portfolio exploration backed by AST-validated SQL and audit logs.

**Prohibited uses:**
- Live automated credit approvals, rejections, or pricing decisions without independent validation, vintage/OOT back-testing, and regulatory sign-off.
- Generating legally binding adverse-action letters solely from LLM text (this project strictly uses deterministic `TreeSHAP` codes for reason codes).
- Any underwriting decision using unverified/stale datasets or without human-in-the-loop review.

## 3. Architecture, Calibration & Validation Design

- **Dataset:** Kaggle `laotse/credit-risk-dataset` (`32,581` raw → `32,409` cleaned after removing `165` duplicates and `7` impossible outliers: `person_age > 100` or `person_emp_length > 60`).
- **Imputation:** `loan_int_rate` imputed via `loan_grade` median; `person_emp_length` imputed via overall median.
- **Validation Split:** Stratified 80/20 (`25,927` train / `6,482` untouched holdout test, `random_state=42`).
- **Calibration:** `5`-fold `StratifiedKFold` out-of-fold Platt (sigmoid) scaling on clamped log-odds corrects the upward probability shift introduced by `scale_pos_weight`. Nested out-of-fold calibrated probabilities (`oof_predictions.parquet`) are used for cutoff optimization to eliminate test-set peeking.
- **Independent Validation Gap:** As a solo portfolio project, validation is internal cross-validation + holdout back-testing; production deployment requires an independent MRM validation team (Model Risk Second Line of Defense).

### Performance & Leakage Ablation (Holdout Test Set, `n = 6,482`)

| Variant | Raw Features | ROC-AUC | Gini | PR-AUC | KS | Brier (Raw → Cal) | ECE (Raw → Cal) | Mean PD (Raw → Cal) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full** (incl. `loan_grade`, `loan_int_rate`) | 12 | `0.9516` | `0.9032` | `0.9095` | `0.7665` | `0.0689 → 0.0510` | `0.0977 → 0.0065` | `31.48% → 22.22%` |
| **Application-only** (excl. `loan_grade`, `loan_int_rate`) | 10 | `0.9122` | `0.8244` | `0.8302` | `0.6605` | `0.1044 → 0.0795` | `0.1349 → 0.0106` | `35.15% → 22.13%` |

- Actual holdout default rate: **`21.88%`**.
- Post-underwriting circularity lift from `loan_grade` & `loan_int_rate`: **`+0.0394` ROC-AUC** (`+0.0788` Gini).

## 4. Known Dataset Limitations

- **No origination date / static snapshot:** Cannot perform out-of-time (OOT) validation, vintage default curves, or Population Stability Index (PSI) monitoring over calendar windows.
- **US-style retail dataset:** Currency, bureau fields, and risk grades reflect generic consumer-lending semantics rather than Indian RBI SMA-0 / SMA-1 / SMA-2 / 90+ DPD NPA buckets.
- **Single-point policy assumptions:** Default profit calculation assumes 1-year effective horizon; actual profitability depends heavily on LGD, cost of funds, prepayment, and collection costs (see sensitivity grid in `README.md`).

## 5. Fairness & Disparity Audit (Holdout Test Set at Frozen OOF `PD <= 0.18`)

*Disparate Impact Ratio (DIR) = group approval rate ÷ highest-approval group rate within each dimension. TPR = share of actual defaults rejected; FPR = share of non-defaults wrongly rejected.*

| Dimension | Group | Loans | Actual Default % | Approval % | DIR | TPR (Defaults Rejected %) | FPR (Good Loans Rejected %) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `age_band` | `<25` | 2,380 | 22.77% | 71.76% | 0.957 | 87.08% | 10.88% |
| `age_band` | `25-34` | 3,238 | 21.93% | 72.61% | 0.968 | 84.51% | 11.35% |
| `age_band` | `35-44` | 712 | 19.38% | 72.75% | 0.970 | 87.68% | 12.72% |
| `age_band` | `45+` | 152 | 18.42% | 75.00% | 1.000 | 92.86% | 9.68% |
| `income_quartile` | `Q1 (Lowest)` | 1,636 | 39.12% | 49.02% | 0.554 | 92.97% | 24.00% |
| `income_quartile` | `Q2` | 1,606 | 20.80% | 72.85% | 0.823 | 86.23% | 11.64% |
| `income_quartile` | `Q3` | 1,676 | 17.66% | 79.59% | 0.899 | 76.35% | 8.41% |
| `income_quartile` | `Q4 (Highest)` | 1,564 | 9.46% | 88.55% | 1.000 | 74.32% | 4.87% |
| `person_home_ownership` | `OWN` | 533 | 7.88% | 92.12% | 1.000 | 97.62% | 0.20% |
| `person_home_ownership` | `MORTGAGE` | 2,651 | 12.94% | 81.06% | 0.880 | 71.72% | 11.09% |
| `person_home_ownership` | `OTHER` | 23 | 21.74% | 78.26% | 0.850 | 80.00% | 5.56% |
| `person_home_ownership` | `RENT` | 3,275 | 31.39% | 62.08% | 0.674 | 90.27% | 13.97% |

**Fairness observations:**
- **Age bands:** Minimal disparity (DIR `0.957–1.000`), well above the conventional `0.80` benchmark.
- **Income quartiles & renters:** Lower approval rates (`DIR = 0.554` for Q1; `0.674` for `RENT`) correlate strongly with substantially higher observed default rates (`39.12%` and `31.39%`). However, the higher **false-positive rejection rate** for creditworthy Q1 borrowers (`24.00%` vs `4.87%` for Q4) warrants underwriting review / manual exception channels before live deployment.

## 6. Operational Controls, Human Oversight & Kill-Switch

- **Human-in-the-loop override:** Model outputs support—never replace—underwriting officers. Declined applications emit deterministic top-3 `TreeSHAP` reason codes (`src/adverse_action.py`) for transparent review and appeal.
- **GenAI containment & least privilege:** DuckDB runs strictly with `read_only=True`; every LLM-generated query must pass `sqlglot` AST parsing (single `SELECT`/`WITH`, allowlisted `loans_cleaned` table only, no file readers/system functions/cross-joins, bounded `LIMIT`).
- **Numeric grounding & audit trail:** Every currency/percentage token in the Gemini memo is checked against SQL query results (`check_numeric_grounding`). Flagged responses trigger an on-screen warning and set `human_review_flag: true` in `logs/genai_audit.jsonl`.
- **Kill-switch & rollback:** In a live environment, disabling `GEMINI_API_KEY` cleanly isolates the GenAI tab without affecting deterministic PD scoring/SHAP/cutoff views, and policy cutoffs can revert instantaneously to manual credit-grade rules.
- **Data protection / DPDP alignment:** Uses only anonymized public dataset fields with zero PII stored or sent to external APIs (only aggregated table schemas and query result summaries go to Gemini).
