
from pathlib import Path
import json
import gc

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
)

from xgboost import XGBClassifier


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "prepared_improved_data"
MODEL_DIR = BASE_DIR / "models_improved"
REPORT_DIR = BASE_DIR / "reports_improved"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CONFIGURATION
# ==========================================

FEATURES = [
    "total_events",
    "num_views",
    "num_addtocart",
    "num_transactions",
    "num_unique_items",
    "num_sessions",
    "avg_events_per_session",
    "avg_session_duration_sec",
    "view_to_cart_rate",
    "cart_to_purchase_rate",
    "active_days",
    "recency_days",
]

LABELS = {
    "purchase_intent": "label_purchase_intent",
    "conversion": "label_conversion",
    "churn": "label_churn",
}

MODEL_NAMES = [
    "logistic_regression",
    "xgboost",
    "random_forest",
]

RANDOM_STATE = 42


# ==========================================
# 3. MEMORY-CONSCIOUS DATA LOADING
# ==========================================

def load_partition(filename, label_name):

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found: {path}"
        )

    print(f"\nLoading {filename}")
    print("Label:", label_name)

    df = pd.read_parquet(
        path,
        columns=FEATURES + [label_name],
    )

    row_count = len(df)

    # Allocate one feature matrix directly.
    X = np.empty(
        (row_count, len(FEATURES)),
        dtype=np.float32,
        order="C",
    )

    # Fill the matrix one column at a time.
    for index, feature in enumerate(FEATURES):

        X[:, index] = df[feature].to_numpy(
            dtype=np.float32,
            copy=False,
        )

    y = df[label_name].to_numpy(
        dtype=np.int8,
        copy=True,
    )

    print("Rows:", row_count)
    print("Feature shape:", X.shape)
    print("Positive labels:", int(y.sum()))

    del df
    gc.collect()

    return X, y


# ==========================================
# 4. CREATE ONE MODEL AT A TIME
# ==========================================

def create_model(model_name, y_train):

    positive = int(np.sum(y_train))
    negative = len(y_train) - positive

    if positive == 0 or negative == 0:
        raise ValueError(
            "Training data must contain both label classes."
        )

    scale_pos_weight = negative / positive

    if model_name == "logistic_regression":

        return Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=300,
                    solver="lbfgs",
                    random_state=RANDOM_STATE,
                ),
            ),
        ])

    elif model_name == "xgboost":

        return XGBClassifier(
            n_estimators=160,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=5,
            reg_lambda=2,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            max_bin=128,
            n_jobs=2,
            random_state=RANDOM_STATE,
        )

    elif model_name == "random_forest":

        return RandomForestClassifier(
            n_estimators=80,
            max_depth=12,
            min_samples_leaf=10,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=RANDOM_STATE,
        )

    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )


# ==========================================
# 5. SELECT THRESHOLD USING VALIDATION DATA
# ==========================================

def find_best_threshold(
    y_true,
    probabilities,
    task,
):

    candidates = np.unique(
        np.concatenate([
            np.quantile(
                probabilities,
                np.linspace(0, 1, 201),
            ),
            np.array([0.5]),
        ])
    )

    best_threshold = 0.5
    best_score = -1.0

    for threshold in candidates:

        predictions = (
            probabilities >= threshold
        ).astype(np.int8)

        if task == "churn":

            score = f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )

        else:

            score = f1_score(
                y_true,
                predictions,
                zero_division=0,
            )

        if score > best_score:

            best_score = score
            best_threshold = float(threshold)

    return best_threshold, float(best_score)


# ==========================================
# 6. EVALUATE MODEL
# ==========================================

def evaluate_model(
    y_true,
    probabilities,
    threshold,
):

    predictions = (
        probabilities >= threshold
    ).astype(np.int8)

    return {

        "threshold": float(threshold),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                predictions,
            )
        ),

        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).tolist(),

        "classification_report": classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["Negative", "Positive"],
            output_dict=True,
            zero_division=0,
        ),
    }


# ==========================================
# 7. SAVE VALIDATION PROGRESS
# ==========================================

def save_validation_progress(
    results,
    detailed_results,
):

    pd.DataFrame(results).to_csv(
        REPORT_DIR / "validation_thresholds.csv",
        index=False,
    )

    with open(
        REPORT_DIR / "validation_results.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            detailed_results,
            file,
            indent=4,
        )


# ==========================================
# 8. SAVE TEST PROGRESS
# ==========================================

def save_test_progress(
    results,
    detailed_results,
):

    pd.DataFrame(results).to_csv(
        REPORT_DIR / "improved_model_comparison.csv",
        index=False,
    )

    with open(
        REPORT_DIR / "improved_detailed_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            detailed_results,
            file,
            indent=4,
        )


# ==========================================
# 9. TRAIN AND VALIDATE MODELS
# ==========================================

def train_all_models():

    print("\n" + "=" * 60)
    print("IMPROVED CUSTOMER INTELLIGENCE EXPERIMENT")
    print("=" * 60)

    validation_results = []
    validation_details = {}

    for task, label_name in LABELS.items():

        print("\n" + "=" * 60)
        print("TASK:", task.upper())
        print("=" * 60)

        # Load only the current task's label.
        X_fit, y_fit = load_partition(
            "fit_data.parquet",
            label_name,
        )

        X_val, y_val = load_partition(
            "validation_data.parquet",
            label_name,
        )

        print("\nFit rows:", len(y_fit))
        print("Validation rows:", len(y_val))

        for model_name in MODEL_NAMES:

            print("\n" + "-" * 50)
            print("Training:", model_name)
            print("Task:", task)
            print("-" * 50)

            model = create_model(
                model_name,
                y_fit,
            )

            # Train using fit data only.
            model.fit(
                X_fit,
                y_fit,
            )

            print("Training completed.")

            # Predict validation probabilities.
            probabilities = model.predict_proba(
                X_val
            )[:, 1]

            # Choose threshold using validation data.
            threshold, validation_score = find_best_threshold(
                y_val,
                probabilities,
                task,
            )

            print("Selected threshold:", threshold)
            print("Validation score:", validation_score)

            # Save trained model and threshold.
            model_path = (
                MODEL_DIR /
                f"{task}_{model_name}.joblib"
            )

            joblib.dump(
                {
                    "model": model,
                    "threshold": threshold,
                    "features": FEATURES,
                    "task": task,
                    "label": label_name,
                },
                model_path,
                compress=1,
            )

            print("Saved:", model_path)

            key = f"{task}_{model_name}"

            validation_details[key] = {
                "validation_threshold": threshold,
                "validation_tuning_score": validation_score,
            }

            validation_results.append({
                "task": task,
                "model": model_name,
                "validation_threshold": threshold,
                "validation_tuning_score": validation_score,
            })

            save_validation_progress(
                validation_results,
                validation_details,
            )

            # Release memory before next model.
            del model
            del probabilities
            gc.collect()

        # Release this task's training and validation data.
        del X_fit, y_fit, X_val, y_val
        gc.collect()

    print("\nAll models trained and saved.")


# ==========================================
# 10. FINAL TEST EVALUATION
# ==========================================

def evaluate_all_models():

    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION")
    print("=" * 60)

    final_results = []
    final_details = {}

    for task, label_name in LABELS.items():

        print("\n" + "=" * 60)
        print("TEST TASK:", task.upper())
        print("=" * 60)

        # Load only one test label at a time.
        X_test, y_test = load_partition(
            "test_data.parquet",
            label_name,
        )

        for model_name in MODEL_NAMES:

            print("\nEvaluating:", model_name)

            model_path = (
                MODEL_DIR /
                f"{task}_{model_name}.joblib"
            )

            if not model_path.exists():

                raise FileNotFoundError(
                    f"Trained model not found: {model_path}"
                )

            saved = joblib.load(model_path)

            model = saved["model"]
            threshold = saved["threshold"]

            probabilities = model.predict_proba(
                X_test
            )[:, 1]

            metrics = evaluate_model(
                y_test,
                probabilities,
                threshold,
            )

            print("\nThreshold:", threshold)
            print("Precision:", metrics["precision"])
            print("Recall:", metrics["recall"])
            print("F1:", metrics["f1"])
            print("Macro-F1:", metrics["macro_f1"])
            print(
                "Balanced accuracy:",
                metrics["balanced_accuracy"],
            )
            print("PR-AUC:", metrics["pr_auc"])
            print("ROC-AUC:", metrics["roc_auc"])
            print("Confusion matrix:")
            print(metrics["confusion_matrix"])

            final_results.append({
                "task": task,
                "model": model_name,
                "threshold": threshold,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "macro_f1": metrics["macro_f1"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "pr_auc": metrics["pr_auc"],
                "roc_auc": metrics["roc_auc"],
            })

            final_details[
                f"{task}_{model_name}"
            ] = metrics

            save_test_progress(
                final_results,
                final_details,
            )

            # Release memory.
            del model
            del saved
            del probabilities
            gc.collect()

        del X_test, y_test
        gc.collect()

    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 60)

    comparison = pd.DataFrame(final_results)

    print("\nFINAL MODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nModels saved in:")
    print(MODEL_DIR)

    print("\nReports saved in:")
    print(REPORT_DIR)


# ==========================================
# 11. MAIN
# ==========================================

if __name__ == "__main__":

    required_files = [
        DATA_DIR / "fit_data.parquet",
        DATA_DIR / "validation_data.parquet",
        DATA_DIR / "test_data.parquet",
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Required prepared dataset not found: {path}"
            )

    print("\nChecking prepared datasets...")

    for path in required_files:
        print("Found:", path.name)

    train_all_models()

    gc.collect()

    evaluate_all_models()

    print("\nALL EXPERIMENTS COMPLETED SUCCESSFULLY.")
