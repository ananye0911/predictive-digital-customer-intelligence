
from pathlib import Path
import gc
import math

import numpy as np
import pandas as pd
import joblib


BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "prepared_improved_data" / "test_data.parquet"
MODEL_DIR = BASE_DIR / "models_improved"
REPORT_DIR = BASE_DIR / "reports_improved"

REPORT_DIR.mkdir(exist_ok=True)

TASKS = {
    "purchase_intent": "label_purchase_intent",
    "conversion": "label_conversion",
    "churn": "label_churn",
}

MODELS = [
    "logistic_regression",
    "xgboost",
    "random_forest",
]

TOP_K_PERCENTAGES = [1, 5, 10]


def evaluate_top_k(y_true, probabilities):
    results = []

    total_rows = len(y_true)
    total_positives = int(np.sum(y_true))
    prevalence = total_positives / total_rows

    ranking = np.argsort(-probabilities)

    for percentage in TOP_K_PERCENTAGES:
        k = max(1, math.ceil(total_rows * percentage / 100))

        selected_indices = ranking[:k]
        true_positives = int(np.sum(y_true[selected_indices]))

        precision = true_positives / k

        recall = (
            true_positives / total_positives
            if total_positives > 0
            else 0
        )

        lift = (
            precision / prevalence
            if prevalence > 0
            else 0
        )

        results.append({
            "top_k_percent": percentage,
            "selected_rows": k,
            "true_positives": true_positives,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "lift_at_k": lift,
            "overall_prevalence": prevalence,
        })

    return results


def main():
    print("\nSTARTING TOP-K EVALUATION")

    feature_columns = [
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

    output = []

    for task, label in TASKS.items():

        print(f"\nEvaluating task: {task}")

        columns = feature_columns + [label, "visitorid", "cutoff_date"]

        data = pd.read_parquet(
            DATA_FILE,
            columns=columns
        )

        X = data[feature_columns].to_numpy(dtype=np.float32)
        y = data[label].to_numpy(dtype=np.int8)

        for model_name in MODELS:

            model_path = (
                MODEL_DIR /
                f"{task}_{model_name}.joblib"
            )

            bundle = joblib.load(model_path)

            model = bundle["model"]

            print(f"  Model: {model_name}")

            probabilities = model.predict_proba(X)[:, 1]

            metrics = evaluate_top_k(y, probabilities)

            for metric in metrics:
                output.append({
                    "task": task,
                    "model": model_name,
                    **metric,
                })

            del bundle, model, probabilities
            gc.collect()

        del data, X, y
        gc.collect()

    report = pd.DataFrame(output)

    report_path = REPORT_DIR / "top_k_evaluation.csv"

    report.to_csv(report_path, index=False)

    print("\nTOP-K EVALUATION COMPLETED")
    print(report.to_string(index=False))

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
