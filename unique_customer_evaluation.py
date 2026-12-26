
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


def calculate_top_k(y_true, probabilities):

    total = len(y_true)
    positives = int(y_true.sum())

    prevalence = positives / total if total else 0

    ranking = np.argsort(-probabilities)

    results = []

    for percentage in [1, 5, 10]:

        k = max(1, math.ceil(total * percentage / 100))

        selected = ranking[:k]

        true_positives = int(y_true[selected].sum())

        precision = true_positives / k

        recall = (
            true_positives / positives
            if positives else 0
        )

        lift = (
            precision / prevalence
            if prevalence else 0
        )

        results.append({
            "top_k_percent": percentage,
            "unique_customers_selected": k,
            "true_positives": true_positives,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "lift_at_k": lift,
            "overall_prevalence": prevalence,
        })

    return results


def main():

    print("\nSTARTING UNIQUE-CUSTOMER EVALUATION")

    output = []

    for task, label in TASKS.items():

        print(f"\nTask: {task}")

        columns = FEATURES + [
            label,
            "visitorid",
            "cutoff_date",
        ]

        data = pd.read_parquet(
            DATA_FILE,
            columns=columns
        )

        # Sort snapshots chronologically.
        data["cutoff_date"] = pd.to_datetime(
            data["cutoff_date"]
        )

        # Keep the latest snapshot for each visitor.
        data = (
            data.sort_values("cutoff_date")
            .drop_duplicates(
                subset="visitorid",
                keep="last"
            )
            .reset_index(drop=True)
        )

        print("Unique customers:", len(data))

        X = data[FEATURES].to_numpy(
            dtype=np.float32
        )

        y = data[label].to_numpy(
            dtype=np.int8
        )

        for model_name in MODELS:

            print(f"  Model: {model_name}")

            model_path = (
                MODEL_DIR /
                f"{task}_{model_name}.joblib"
            )

            bundle = joblib.load(model_path)

            model = bundle["model"]

            probabilities = model.predict_proba(X)[:, 1]

            metrics = calculate_top_k(
                y,
                probabilities
            )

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

    report_path = (
        REPORT_DIR /
        "unique_customer_top_k.csv"
    )

    report.to_csv(
        report_path,
        index=False
    )

    print("\nUNIQUE-CUSTOMER EVALUATION COMPLETED")

    print(report.to_string(index=False))

    print("\nReport saved to:")
    print(report_path)


if __name__ == "__main__":
    main()
