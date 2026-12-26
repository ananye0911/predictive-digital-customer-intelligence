
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from pathlib import Path
import gc
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models_improved"

CSV_PATH = (
    BASE.parent /
    "purchase_intent_predictions new.csv"
)

models = [
    "logistic_regression",
    "random_forest",
    "xgboost"
]

results = []

for model_name in models:

    print("\n" + "=" * 55)
    print("EVALUATING:", model_name.upper())
    print("=" * 55)

    bundle_path = (
        MODEL_DIR /
        f"purchase_intent_{model_name}.joblib"
    )

    bundle = joblib.load(bundle_path)

    model = bundle["model"]
    threshold = float(bundle["threshold"])
    features = bundle["features"]

    actual_parts = []
    probability_parts = []

    for chunk in pd.read_csv(
        CSV_PATH,
        chunksize=5000
    ):

        X = chunk[features].copy()

        probabilities = model.predict_proba(X)[:, 1]

        actual_parts.append(
            chunk["label_purchase_intent"].to_numpy()
        )

        probability_parts.append(probabilities)

        del X, probabilities, chunk
        gc.collect()

    y_true = np.concatenate(actual_parts)
    y_prob = np.concatenate(probability_parts)

    y_pred = (y_prob >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    pr_auc = average_precision_score(
        y_true, y_prob
    )

    roc_auc = roc_auc_score(
        y_true, y_prob
    )

    print("Threshold:", round(threshold, 6))
    print("Precision:", round(precision, 6))
    print("Recall:", round(recall, 6))
    print("F1-score:", round(f1, 6))
    print("PR-AUC:", round(pr_auc, 6))
    print("ROC-AUC:", round(roc_auc, 6))
    print("True Positives:", tp)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Negatives:", tn)

    results.append({
        "model": model_name,
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn
    })

    del model, bundle, actual_parts, probability_parts
    del y_true, y_prob, y_pred
    gc.collect()

result_df = pd.DataFrame(results)

result_df.to_csv(
    BASE / "purchase_model_comparison.csv",
    index=False
)

print("\n" + "=" * 55)
print("FINAL MODEL COMPARISON")
print("=" * 55)

print(
    result_df.sort_values(
        "pr_auc",
        ascending=False
    ).to_string(index=False)
)

print("\nSaved: purchase_model_comparison.csv")
