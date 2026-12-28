import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned.parquet"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

NUM_FEATURES_FULL = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "prior_default_flag",
    "loan_to_income_calc",
]

CAT_FEATURES_FULL = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
]

# Post-underwriting features assigned after lender risk evaluation
LEAKAGE_PRONE_FEATURES = {"loan_grade", "loan_int_rate"}

NUM_FEATURES_APP_ONLY = [
    f for f in NUM_FEATURES_FULL if f not in LEAKAGE_PRONE_FEATURES
]
CAT_FEATURES_APP_ONLY = [
    f for f in CAT_FEATURES_FULL if f not in LEAKAGE_PRONE_FEATURES
]

TARGET = "loan_status"


def _to_logit(probs: np.ndarray) -> np.ndarray:
    """Transform probabilities to clamped log-odds for Platt scaling."""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov (KS) separation statistic."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(np.abs(tpr - fpr)))


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE) using equal-frequency quantile bins."""
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=float), "p": np.asarray(y_prob, dtype=float)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), q=n_bins, labels=False)
    total = len(df)
    ece = 0.0
    for _, grp in df.groupby("bin"):
        weight = len(grp) / total
        ece += weight * abs(grp["p"].mean() - grp["y"].mean())
    return float(ece)


def build_decile_table(
    y_true: np.ndarray, y_prob: np.ndarray, n_deciles: int = 10
) -> pd.DataFrame:
    """Build PD calibration and gain/lift table (decile 1 = highest predicted risk)."""
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=float), "p": np.asarray(y_prob, dtype=float)})
    # Rank descending so decile 1 captures the riskiest 10% of borrowers
    df["decile"] = (
        pd.qcut(df["p"].rank(method="first", ascending=False), q=n_deciles, labels=False)
        + 1
    )
    overall_rate = df["y"].mean()
    total_defaults = df["y"].sum()

    rows = []
    cum_defaults = 0.0
    cum_loans = 0
    for decile, grp in df.groupby("decile", sort=True):
        n_loans = len(grp)
        defaults = float(grp["y"].sum())
        cum_defaults += defaults
        cum_loans += n_loans
        actual_rate = grp["y"].mean()
        pred_rate = grp["p"].mean()
        lift = (actual_rate / overall_rate) if overall_rate > 0 else 0.0
        rows.append(
            {
                "decile": int(decile),
                "loans": n_loans,
                "defaults": int(defaults),
                "min_pd_pct": round(grp["p"].min() * 100, 2),
                "max_pd_pct": round(grp["p"].max() * 100, 2),
                "mean_pred_pd_pct": round(pred_rate * 100, 2),
                "actual_default_rate_pct": round(actual_rate * 100, 2),
                "calibration_gap_pp": round((pred_rate - actual_rate) * 100, 2),
                "cum_defaults_pct": round(
                    (cum_defaults / total_defaults) * 100 if total_defaults > 0 else 0.0,
                    2,
                ),
                "lift": round(lift, 2),
            }
        )
    return pd.DataFrame(rows)


def _fit_and_score_variant(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    num_features: list[str],
    cat_features: list[str],
    variant_name: str,
) -> dict[str, Any]:
    """Train XGBoost + 5-fold out-of-fold Platt calibration for one feature set."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_features,
            ),
        ],
        verbose_feature_names_out=False,
    )

    X_train_enc = preprocessor.fit_transform(X_train[num_features + cat_features])
    X_test_enc = preprocessor.transform(X_test[num_features + cat_features])
    feature_names = list(preprocessor.get_feature_names_out())

    X_train_df = pd.DataFrame(X_train_enc, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_enc, columns=feature_names, index=X_test.index)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_raw_probs = cross_val_predict(
        model, X_train_df, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    oof_logits = _to_logit(oof_raw_probs)

    # Out-of-fold Platt probabilities so cutoff optimization sees strictly out-of-fold PDs
    oof_cal_probs = cross_val_predict(
        LogisticRegression(), oof_logits, y_train, cv=cv, method="predict_proba"
    )[:, 1]

    # Fit final Platt calibrator & XGBoost on 100% of training split
    calibrator = LogisticRegression()
    calibrator.fit(oof_logits, y_train)
    model.fit(X_train_df, y_train)

    raw_pd_probs = model.predict_proba(X_test_df)[:, 1]
    pd_probs = calibrator.predict_proba(_to_logit(raw_pd_probs))[:, 1]

    roc_auc = float(roc_auc_score(y_test, pd_probs))
    pr_auc = float(average_precision_score(y_test, pd_probs))
    gini = 2.0 * roc_auc - 1.0
    ks = compute_ks_statistic(y_test.values, pd_probs)
    brier_raw = float(brier_score_loss(y_test, raw_pd_probs))
    brier_cal = float(brier_score_loss(y_test, pd_probs))
    ece_raw = compute_ece(y_test.values, raw_pd_probs)
    ece_cal = compute_ece(y_test.values, pd_probs)

    metrics = {
        "variant": variant_name,
        "n_raw_features": len(num_features) + len(cat_features),
        "n_encoded_features": len(feature_names),
        "excluded_features": sorted(LEAKAGE_PRONE_FEATURES)
        if variant_name == "application_only"
        else [],
        "roc_auc": round(roc_auc, 4),
        "gini": round(gini, 4),
        "pr_auc": round(pr_auc, 4),
        "ks_statistic": round(ks, 4),
        "brier_raw": round(brier_raw, 4),
        "brier_calibrated": round(brier_cal, 4),
        "ece_raw": round(ece_raw, 4),
        "ece_calibrated": round(ece_cal, 4),
        "mean_pd_raw": round(float(raw_pd_probs.mean()), 4),
        "mean_pd_calibrated": round(float(pd_probs.mean()), 4),
        "actual_default_rate": round(float(y_test.mean()), 4),
    }

    return {
        "metrics": metrics,
        "model": model,
        "preprocessor": preprocessor,
        "calibrator": calibrator,
        "feature_names": feature_names,
        "X_test_df": X_test_df,
        "oof_raw_probs": oof_raw_probs,
        "oof_cal_probs": oof_cal_probs,
        "raw_pd_probs": raw_pd_probs,
        "pd_probs": pd_probs,
    }


def train_and_explain() -> dict[str, Any]:
    df = pd.read_parquet(DATA_PATH)
    X = df[NUM_FEATURES_FULL + CAT_FEATURES_FULL]
    y = df[TARGET]

    # Single stratified 80/20 split shared across both ablation variants
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("=== Training Full Model (includes loan_grade & loan_int_rate) ===")
    full_res = _fit_and_score_variant(
        X_train, X_test, y_train, y_test,
        NUM_FEATURES_FULL, CAT_FEATURES_FULL, "full",
    )

    print("=== Training Application-Only Model (excludes loan_grade & loan_int_rate) ===")
    app_res = _fit_and_score_variant(
        X_train, X_test, y_train, y_test,
        NUM_FEATURES_APP_ONLY, CAT_FEATURES_APP_ONLY, "application_only",
    )

    # Print side-by-side ablation table
    ablation = {
        "split": {
            "total_rows": len(df),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "test_size": 0.20,
            "random_state": 42,
            "cv_folds": 5,
        },
        "models": [full_res["metrics"], app_res["metrics"]],
        "auc_delta_full_minus_app_only": round(
            full_res["metrics"]["roc_auc"] - app_res["metrics"]["roc_auc"], 4
        ),
        "gini_delta_full_minus_app_only": round(
            full_res["metrics"]["gini"] - app_res["metrics"]["gini"], 4
        ),
    }

    print("\n--- Leakage Ablation Summary (Holdout Test Set) ---")
    print(pd.DataFrame(ablation["models"]).to_string(index=False))
    print(
        f"ROC-AUC lift from loan_grade & loan_int_rate: "
        f"+{ablation['auc_delta_full_minus_app_only']:.4f}"
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save primary (full) model bundle + app-only metrics for governance
    joblib.dump(
        {
            "model": full_res["model"],
            "preprocessor": full_res["preprocessor"],
            "calibrator": full_res["calibrator"],
            "feature_names": full_res["feature_names"],
            "metrics": full_res["metrics"],
        },
        MODELS_DIR / "xgb_pd_bundle.joblib",
    )

    # Save ablation metrics JSON
    (OUTPUT_DIR / "ablation_metrics.json").write_text(
        json.dumps(ablation, indent=2) + "\n"
    )

    # Export OOF training predictions (for leak-free profit cutoff selection)
    oof_results = X_train.copy()
    oof_results["actual_default"] = y_train.values
    oof_results["raw_pd_prob"] = np.round(full_res["oof_raw_probs"], 6)
    oof_results["pd_prob"] = np.round(full_res["oof_cal_probs"], 6)
    oof_results.to_parquet(OUTPUT_DIR / "oof_predictions.parquet", index=False)

    # Export untouched holdout test predictions
    test_results = X_test.copy()
    test_results["actual_default"] = y_test.values
    test_results["raw_pd_prob"] = np.round(full_res["raw_pd_probs"], 6)
    test_results["pd_prob"] = np.round(full_res["pd_probs"], 6)
    test_results["app_only_pd_prob"] = np.round(app_res["pd_probs"], 6)
    test_results.to_parquet(OUTPUT_DIR / "test_predictions.parquet", index=False)

    # Export decile calibration & gain/lift table
    decile_df = build_decile_table(y_test.values, full_res["pd_probs"], n_deciles=10)
    decile_df.to_parquet(OUTPUT_DIR / "calibration_deciles.parquet", index=False)
    print("\n--- Calibration & Gain/Lift by PD Decile (Full Model, Holdout) ---")
    print(decile_df.to_string(index=False))

    # Compute SHAP values on holdout test set (primary model)
    explainer = shap.TreeExplainer(full_res["model"])
    shap_values = explainer.shap_values(full_res["X_test_df"])

    shap_summary = (
        pd.DataFrame(
            {
                "feature": full_res["feature_names"],
                "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_summary.to_parquet(OUTPUT_DIR / "shap_summary.parquet", index=False)

    shap_sample = pd.DataFrame(shap_values[:1000], columns=full_res["feature_names"])
    shap_sample["pd_prob"] = np.round(full_res["pd_probs"][:1000], 6)
    shap_sample["actual_default"] = y_test.values[:1000]
    shap_sample.to_parquet(OUTPUT_DIR / "shap_values_sample.parquet", index=False)

    print("\n--- Top 8 Global Risk Drivers (Mean |SHAP|) ---")
    print(shap_summary.head(8).to_string(index=False))
    print(f"\nSaved model bundle -> {MODELS_DIR / 'xgb_pd_bundle.joblib'}")
    print(f"Saved OOF, test, decile, ablation & SHAP exports -> {OUTPUT_DIR}")
    return ablation


if __name__ == "__main__":
    train_and_explain()
