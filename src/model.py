from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned.parquet"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

NUM_FEATURES = [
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

CAT_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
]

TARGET = "loan_status"


def _to_logit(probs: np.ndarray) -> np.ndarray:
    """Transform probabilities to clamped log-odds for Platt scaling."""
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def train_and_explain() -> None:
    df = pd.read_parquet(DATA_PATH)
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]

    # Stratified split preserves the ~21% default rate in both train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUM_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CAT_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )

    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    X_train_df = pd.DataFrame(X_train_enc, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_enc, columns=feature_names, index=X_test.index)

    # Handle class imbalance via scale_pos_weight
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
    # Fit out-of-fold Platt (sigmoid) calibrator on training set to correct scale_pos_weight shift
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_raw_probs = cross_val_predict(
        model, X_train_df, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    calibrator = LogisticRegression()
    calibrator.fit(_to_logit(oof_raw_probs), y_train)

    # Fit final model on 100% of training split
    model.fit(X_train_df, y_train)

    # Evaluate raw vs. Platt-calibrated PDs on holdout test set
    raw_pd_probs = model.predict_proba(X_test_df)[:, 1]
    pd_probs = calibrator.predict_proba(_to_logit(raw_pd_probs))[:, 1]
    roc_auc = roc_auc_score(y_test, pd_probs)
    pr_auc = average_precision_score(y_test, pd_probs)
    brier_raw = brier_score_loss(y_test, raw_pd_probs)
    brier_cal = brier_score_loss(y_test, pd_probs)

    print(f"Test ROC-AUC       : {roc_auc:.4f}")
    print(f"Test PR-AUC        : {pr_auc:.4f}")
    print(f"Brier Score (raw)  : {brier_raw:.4f} (mean PD={raw_pd_probs.mean():.4f} vs actual={y_test.mean():.4f})")
    print(f"Brier Score (Platt): {brier_cal:.4f} (mean PD={pd_probs.mean():.4f} vs actual={y_test.mean():.4f})")

    # Save model + preprocessor + Platt calibrator bundle
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "preprocessor": preprocessor,
            "calibrator": calibrator,
            "feature_names": feature_names,
        },
        MODELS_DIR / "xgb_pd_bundle.joblib",
    )

    # Export test set with calibrated PDs (and raw PDs for audit)
    test_results = X_test.copy()
    test_results["actual_default"] = y_test.values
    test_results["raw_pd_prob"] = np.round(raw_pd_probs, 6)
    test_results["pd_prob"] = np.round(pd_probs, 6)
    test_results.to_parquet(OUTPUT_DIR / "test_predictions.parquet", index=False)

    # Compute SHAP values on test set
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_df)

    # 1. Global feature importance (mean |SHAP|)
    shap_summary = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.abs(shap_values).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_summary.to_parquet(OUTPUT_DIR / "shap_summary.parquet", index=False)

    # 2. Row-level SHAP values (first 1,000 test borrowers for fast dashboard lookup)
    shap_sample = pd.DataFrame(shap_values[:1000], columns=feature_names)
    shap_sample["pd_prob"] = np.round(pd_probs[:1000], 6)
    shap_sample["actual_default"] = y_test.values[:1000]
    shap_sample.to_parquet(OUTPUT_DIR / "shap_values_sample.parquet", index=False)

    print("\n--- Top 8 Global Risk Drivers (Mean |SHAP|) ---")
    print(shap_summary.head(8).to_string(index=False))
    print(f"\nSaved model bundle -> {MODELS_DIR / 'xgb_pd_bundle.joblib'}")
    print(f"Saved predictions & SHAP exports -> {OUTPUT_DIR}")


if __name__ == "__main__":
    train_and_explain()