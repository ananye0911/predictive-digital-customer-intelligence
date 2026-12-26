
from pathlib import Path
import gc
import os
import tempfile

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from decision_engine import (
    generate_recommendation,
    generate_bulk_recommendations
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Predictive Customer Intelligence",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models_improved"

# Smaller batches to reduce RAM usage.
BATCH_SIZE = 1000


# ==================================================
# MODEL LOADING
# ==================================================

@st.cache_resource
def load_model(task, model_name):

    model_path = MODEL_DIR / f"{task}_{model_name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    return joblib.load(model_path)


# ==================================================
# SHARED OPTIONS
# ==================================================

task_options = {
    "Purchase Intent": "purchase_intent",
    "Conversion": "conversion",
    "Churn Risk": "churn"
}

model_options = {
    "Logistic Regression": "logistic_regression",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost"
}

feature_labels = {
    "total_events": "Total Events",
    "num_views": "Number of Views",
    "num_addtocart": "Add to Cart Events",
    "num_transactions": "Transactions",
    "num_unique_items": "Unique Items",
    "num_sessions": "Number of Sessions",
    "avg_events_per_session": "Average Events per Session",
    "avg_session_duration_sec": "Average Session Duration (seconds)",
    "view_to_cart_rate": "View to Cart Rate",
    "cart_to_purchase_rate": "Cart to Purchase Rate",
    "active_days": "Active Days",
    "recency_days": "Recency (days)"
}


# ==================================================
# VALIDATION FUNCTION
# ==================================================

def validate_batch(batch, features):

    rate_features = [
        "view_to_cart_rate",
        "cart_to_purchase_rate"
    ]

    for col in features:

        batch[col] = pd.to_numeric(
            batch[col],
            errors="coerce"
        )

    values = batch[features].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(values).all():

        raise ValueError(
            "Missing, non-numeric or infinite values found."
        )

    for col in rate_features:

        if col in features and batch[col].lt(0).any():

            raise ValueError(
                f"{col} cannot contain negative values."
            )

    for col in ["active_days", "recency_days"]:

        if col in features:

            if (
                batch[col].lt(0).any()
                or batch[col].gt(30).any()
            ):

                raise ValueError(
                    f"{col} must be between 0 and 30."
                )

    for col in features:

        if col not in rate_features:

            if batch[col].lt(0).any():

                raise ValueError(
                    f"{col} cannot contain negative values."
                )

    return batch


# ==================================================
# COUNT CSV ROWS WITHOUT LOADING INTO MEMORY
# ==================================================

def count_csv_rows(input_path):

    with open(input_path, "rb") as file:

        total_lines = sum(
            1 for _ in file
        )

    return max(total_lines - 1, 0)


# ==================================================
# CHUNKED BULK PREDICTION FUNCTION
# ==================================================

def generate_bulk_predictions(
    input_path,
    bundle,
    recommendation_bundles,
    output_path,
    progress_bar,
    status,
    estimated_rows
):

    features = bundle["features"]
    threshold = float(bundle["threshold"])
    model = bundle["model"]

    total_rows = 0
    positive_count = 0
    negative_count = 0

    first_preview = None
    first_chunk = True

    all_features = list(dict.fromkeys(
        feature
        for rec_bundle in recommendation_bundles.values()
        for feature in rec_bundle["features"]
    ))

    try:

        chunks = pd.read_csv(
            input_path,
            chunksize=BATCH_SIZE
        )

        for chunk in chunks:

            if chunk.empty:
                continue

            missing_features = [
                feature
                for feature in all_features
                if feature not in chunk.columns
            ]

            if missing_features:

                raise ValueError(
                    "Missing required features: "
                    + ", ".join(missing_features)
                )

            chunk = validate_batch(
                chunk,
                all_features
            )

            # ------------------------------------------
            # SELECTED TASK PREDICTION
            # ------------------------------------------

            probabilities = model.predict_proba(
                chunk[features]
            )[:, 1]

            predictions = (
                probabilities >= threshold
            ).astype(np.int8)

            chunk["predicted_probability"] = probabilities

            chunk["predicted_probability_percent"] = (
                probabilities * 100
            )

            chunk["prediction"] = predictions

            chunk["prediction_result"] = np.where(
                predictions == 1,
                "Positive",
                "Negative"
            )

            # ------------------------------------------
            # ALL THREE CUSTOMER INTELLIGENCE SCORES
            # ------------------------------------------

            for task_name, rec_bundle in recommendation_bundles.items():

                rec_features = rec_bundle["features"]

                rec_probabilities = (
                    rec_bundle["model"].predict_proba(
                        chunk[rec_features]
                    )[:, 1]
                )

                chunk[f"{task_name}_probability"] = (
                    rec_probabilities
                )

                chunk[f"{task_name}_score_percent"] = (
                    rec_probabilities * 100
                )

                del rec_probabilities

            # ------------------------------------------
            # BUSINESS RECOMMENDATIONS
            # ------------------------------------------

            chunk = generate_bulk_recommendations(
                chunk
            )

            # ------------------------------------------
            # UPDATE COUNTS
            # ------------------------------------------

            positive_count += int(
                np.count_nonzero(predictions == 1)
            )

            negative_count += int(
                np.count_nonzero(predictions == 0)
            )

            total_rows += len(chunk)

            # Keep only 10 rows for preview.
            if first_preview is None:

                first_preview = chunk.head(10).copy()

            # ------------------------------------------
            # SAVE CURRENT BATCH
            # ------------------------------------------

            chunk.to_csv(
                output_path,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False
            )

            first_chunk = False

            # ------------------------------------------
            # UPDATE PROGRESS
            # ------------------------------------------

            progress_bar.progress(
                min(
                    total_rows / max(estimated_rows, 1),
                    1.0
                )
            )

            status.text(
                f"Processed {total_rows:,} customers | "
                f"Positive: {positive_count:,} | "
                f"Negative: {negative_count:,}"
            )

            del probabilities
            del predictions
            del chunk

            gc.collect()

        progress_bar.progress(1.0)

        return {
            "total": total_rows,
            "positive": positive_count,
            "negative": negative_count,
            "preview": first_preview
        }

    finally:

        gc.collect()


# ==================================================
# HEADER
# ==================================================

st.title(
    "📊 Predictive Digital Customer Intelligence Platform"
)

st.markdown(
    "AI-powered customer behaviour analysis, prediction "
    "and decision support."
)

st.divider()


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("Navigation")

page = st.sidebar.selectbox(
    "Select Section",
    [
        "Dashboard Overview",
        "Customer Prediction",
        "Bulk CSV Prediction"
    ]
)


# ==================================================
# DASHBOARD OVERVIEW
# ==================================================

if page == "Dashboard Overview":

    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Raw Events", "2.75 Million")
    col2.metric("Unique Visitors", "1.40 Million")
    col3.metric("Prediction Tasks", "3")
    col4.metric("Trained Models", "9")

    st.divider()

    st.subheader("Available Prediction Tasks")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### 🛒 Purchase Intent")

        st.write(
            "Predicts whether a customer will show "
            "purchase intent within the next 7 days."
        )

    with col2:

        st.markdown("### 💳 Conversion")

        st.write(
            "Predicts whether a customer will complete "
            "a transaction within the next 7 days."
        )

    with col3:

        st.markdown("### 🔄 Churn Risk")

        st.write(
            "Predicts whether a customer will have "
            "no recorded activity in the next 30 days."
        )

    st.divider()

    st.subheader("Analytics and Decision Support")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Predictive Analytics")

        st.write(
            "Uses trained machine learning models to "
            "estimate customer purchase intent, conversion "
            "and 30-day inactivity."
        )

    with col2:

        st.markdown("### Prescriptive Analytics")

        st.write(
            "Uses a rule-based decision engine to convert "
            "customer behaviour and model outputs into "
            "actionable business recommendations."
        )

    st.divider()

    st.info(
        "Use the sidebar to access individual customer "
        "or bulk customer predictions."
    )


# ==================================================
# CUSTOMER PREDICTION
# ==================================================

elif page == "Customer Prediction":

    st.header("Customer Behaviour Prediction")

    st.write(
        "Enter customer behaviour features calculated "
        "from the previous 30-day observation window."
    )

    selected_task = st.selectbox(
        "Select Prediction Task",
        list(task_options.keys())
    )

    selected_model = st.selectbox(
        "Select Machine Learning Model",
        list(model_options.keys())
    )

    task = task_options[selected_task]
    model_name = model_options[selected_model]

    st.divider()

    st.subheader("Customer Behaviour Information")

    try:

        bundle = load_model(
            task,
            model_name
        )

        features = bundle["features"]
        threshold = float(bundle["threshold"])

        with st.form("customer_prediction_form"):

            input_values = {}

            columns = st.columns(3)

            for i, feature in enumerate(features):

                with columns[i % 3]:

                    label = feature_labels.get(
                        feature,
                        feature
                    )

                    if feature in [
                        "view_to_cart_rate",
                        "cart_to_purchase_rate"
                    ]:

                        input_values[feature] = st.number_input(
                            label,
                            min_value=0.0,
                            value=0.0,
                            step=0.0001,
                            format="%.5f"
                        )

                    elif feature == "active_days":

                        input_values[feature] = st.number_input(
                            label,
                            min_value=0,
                            max_value=30,
                            value=0,
                            step=1
                        )

                    elif feature == "recency_days":

                        input_values[feature] = st.number_input(
                            label,
                            min_value=0.0,
                            max_value=30.0,
                            value=0.0,
                            step=0.00001,
                            format="%.5f"
                        )

                    else:

                        input_values[feature] = st.number_input(
                            label,
                            min_value=0.0,
                            value=0.0,
                            step=1.0,
                            format="%.5f"
                        )

            submitted = st.form_submit_button(
                "Predict Customer Behaviour",
                type="primary"
            )

        if submitted:

            input_df = pd.DataFrame(
                [[input_values[f] for f in features]],
                columns=features
            )

            probability = float(
                bundle["model"].predict_proba(
                    input_df
                )[0][1]
            )

            prediction = int(
                probability >= threshold
            )

            st.divider()

            st.subheader("Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Model Score",
                f"{probability * 100:.2f}%"
            )

            col2.metric(
                "Decision Threshold",
                f"{threshold * 100:.2f}%"
            )

            col3.metric(
                "Selected Model",
                selected_model
            )

            st.progress(probability)

            if prediction == 1:

                st.success(
                    f"Positive prediction: {selected_task}"
                )

            else:

                st.warning(
                    f"Negative prediction: {selected_task}"
                )

            st.caption(
                "The model score is a predicted probability. "
                "Classification uses the validation threshold."
            )

            # ------------------------------------------
            # THREE-TASK PREDICTION SCORES
            # ------------------------------------------

            st.divider()

            st.subheader(
                "Customer Intelligence Scores"
            )

            recommendation_scores = {}

            for recommendation_task in task_options.values():

                recommendation_bundle = load_model(
                    recommendation_task,
                    model_name
                )

                recommendation_features = (
                    recommendation_bundle["features"]
                )

                missing_features = [
                    feature
                    for feature in recommendation_features
                    if feature not in input_values
                ]

                if missing_features:

                    raise ValueError(
                        "Missing customer features: "
                        + ", ".join(missing_features)
                    )

                recommendation_input = pd.DataFrame(
                    [{
                        feature: input_values[feature]
                        for feature in recommendation_features
                    }]
                )

                recommendation_probability = float(
                    recommendation_bundle["model"].predict_proba(
                        recommendation_input
                    )[0][1]
                )

                recommendation_scores[
                    recommendation_task
                ] = recommendation_probability

            score_col1, score_col2, score_col3 = st.columns(3)

            score_col1.metric(
                "Purchase Intent Score",
                f"{recommendation_scores['purchase_intent'] * 100:.2f}%"
            )

            score_col2.metric(
                "Conversion Score",
                f"{recommendation_scores['conversion'] * 100:.2f}%"
            )

            score_col3.metric(
                "30-Day Inactivity Score",
                f"{recommendation_scores['churn'] * 100:.2f}%"
            )

            # ------------------------------------------
            # BUSINESS RECOMMENDATION ENGINE
            # ------------------------------------------

            recommendation = generate_recommendation(
                customer=input_values,
                purchase_intent_probability=(
                    recommendation_scores["purchase_intent"]
                ),
                conversion_probability=(
                    recommendation_scores["conversion"]
                ),
                churn_probability=(
                    recommendation_scores["churn"]
                )
            )

            st.divider()

            st.subheader(
                "AI-Powered Business Recommendations"
            )

            recommendation_col1, recommendation_col2 = (
                st.columns(2)
            )

            recommendation_col1.metric(
                "Recommendation Priority",
                recommendation["priority"]
            )

            recommendation_col2.metric(
                "Recommended Business Action",
                recommendation["recommended_action"]
            )

            st.markdown("**Why this recommendation?**")

            st.write(
                recommendation["reason"]
            )

            st.markdown(
                "**Suggested Business Intervention**"
            )

            st.info(
                recommendation["suggested_intervention"]
            )

            st.caption(
                "Recommendations are generated using prototype "
                "rule-based business logic. Model scores are not "
                "calibrated probabilities and should be interpreted "
                "as model outputs rather than guaranteed outcomes."
            )

            with st.expander(
                "View recommendation details"
            ):

                st.json(recommendation)

    except Exception as error:

        st.error(
            f"Unable to load or run the model: {error}"
        )


# ==================================================
# BULK CSV PREDICTION AND RECOMMENDATIONS
# ==================================================

elif page == "Bulk CSV Prediction":

    st.header("📁 Bulk Customer Intelligence")

    st.write(
        "Generate purchase intent, conversion, churn "
        "predictions and business recommendations "
        "for multiple customers."
    )

    st.info(
        "The input CSV must contain all 12 engineered "
        "customer behaviour features. The application "
        "reads the CSV directly from the project folder "
        "to reduce memory usage."
    )

    selected_task = st.selectbox(
        "Select Prediction Task",
        list(task_options.keys()),
        key="bulk_task"
    )

    selected_model = st.selectbox(
        "Select Machine Learning Model",
        list(model_options.keys()),
        key="bulk_model"
    )

    task = task_options[selected_task]
    model_name = model_options[selected_model]

    input_filename = st.text_input(
        "CSV filename in project folder",
        value="purchase_intent_test_evaluation.csv",
        key="bulk_csv_filename"
    ).strip()

    if input_filename:

        try:

            # ------------------------------------------
            # VALIDATE INPUT FILE
            # ------------------------------------------

            if Path(input_filename).name != input_filename:

                raise ValueError(
                    "Enter only the CSV filename, not a folder path."
                )

            input_path = BASE_DIR / input_filename

            if not input_path.is_file():

                raise FileNotFoundError(
                    f"File not found in project folder: {input_filename}"
                )

            if input_path.suffix.lower() != ".csv":

                raise ValueError(
                    "Please provide a CSV file."
                )

            file_size_mb = (
                input_path.stat().st_size / (1024 * 1024)
            )

            st.write(
                f"Input file: {input_filename} | "
                f"Size: {file_size_mb:.2f} MB"
            )

            # ------------------------------------------
            # FILE PREVIEW
            # ------------------------------------------

            preview = pd.read_csv(
                input_path,
                nrows=10
            )

            st.subheader("Customer Data Preview")

            st.dataframe(
                preview,
                width="stretch"
            )

            del preview
            gc.collect()

            # ------------------------------------------
            # LOAD SELECTED MODEL
            # ------------------------------------------

            bundle = load_model(
                task,
                model_name
            )

            threshold = float(bundle["threshold"])

            # ------------------------------------------
            # LOAD ALL THREE MODELS
            # ------------------------------------------

            recommendation_bundles = {}

            for recommendation_task in task_options.values():

                recommendation_bundles[
                    recommendation_task
                ] = load_model(
                    recommendation_task,
                    model_name
                )

            # ------------------------------------------
            # CHECK REQUIRED FEATURES
            # ------------------------------------------

            all_features = list(dict.fromkeys(
                feature
                for rec_bundle in recommendation_bundles.values()
                for feature in rec_bundle["features"]
            ))

            columns = pd.read_csv(
                input_path,
                nrows=0
            ).columns.tolist()

            missing_features = [
                feature
                for feature in all_features
                if feature not in columns
            ]

            if missing_features:

                raise ValueError(
                    "Missing required features: "
                    + ", ".join(missing_features)
                )

            st.caption(
                f"Selected model: {selected_model} | "
                f"Task: {selected_task} | "
                f"Threshold: {threshold:.5f} | "
                f"Batch size: {BATCH_SIZE:,}"
            )

            st.info(
                "The output will include all three customer "
                "intelligence scores and a rule-based business "
                "recommendation for every customer."
            )

            # ------------------------------------------
            # GENERATE BULK RESULTS
            # ------------------------------------------

            if st.button(
                "Generate Bulk Predictions and Recommendations",
                type="primary"
            ):

                output_file = tempfile.NamedTemporaryFile(
                    prefix="customer_intelligence_",
                    suffix=".csv",
                    delete=False
                )

                output_path = output_file.name
                output_file.close()

                progress_bar = st.progress(0)

                status = st.empty()

                try:

                    status.text(
                        "Counting customer records..."
                    )

                    estimated_rows = count_csv_rows(
                        input_path
                    )

                    if estimated_rows <= 0:

                        raise ValueError(
                            "The CSV contains no customer records."
                        )

                    status.text(
                        f"Starting processing of "
                        f"{estimated_rows:,} customers..."
                    )

                    summary = generate_bulk_predictions(
                        input_path=input_path,
                        bundle=bundle,
                        recommendation_bundles=(
                            recommendation_bundles
                        ),
                        output_path=output_path,
                        progress_bar=progress_bar,
                        status=status,
                        estimated_rows=estimated_rows
                    )

                    if summary["total"] == 0:

                        raise ValueError(
                            "No customer records were processed."
                        )

                    if summary["total"] != estimated_rows:

                        raise ValueError(
                            f"Expected {estimated_rows:,} rows "
                            f"but processed {summary['total']:,}."
                        )

                    # Save results for Streamlit reruns.
                    st.session_state[
                        "bulk_output_path"
                    ] = output_path

                    st.session_state[
                        "bulk_summary"
                    ] = {
                        "total": summary["total"],
                        "positive": summary["positive"],
                        "negative": summary["negative"]
                    }

                    st.session_state[
                        "bulk_task_name"
                    ] = task

                    st.session_state[
                        "bulk_model_name"
                    ] = model_name

                    st.session_state[
                        "bulk_input_filename"
                    ] = input_filename

                    st.success(
                        "Bulk predictions and business "
                        "recommendations generated successfully!"
                    )

                    status.text(
                        f"Completed {summary['total']:,} customers."
                    )

                    if summary["preview"] is not None:

                        st.subheader(
                            "Customer Intelligence Results Preview"
                        )

                        st.dataframe(
                            summary["preview"],
                            width="stretch"
                        )

                    del summary
                    gc.collect()

                except Exception:

                    if os.path.exists(output_path):

                        os.remove(output_path)

                    raise

            # ------------------------------------------
            # DISPLAY SAVED RESULTS
            # ------------------------------------------

            if (
                st.session_state.get("bulk_task_name") == task
                and st.session_state.get("bulk_model_name") == model_name
                and st.session_state.get("bulk_input_filename")
                    == input_filename
                and st.session_state.get("bulk_output_path")
            ):

                output_path = st.session_state[
                    "bulk_output_path"
                ]

                if os.path.exists(output_path):

                    summary = st.session_state[
                        "bulk_summary"
                    ]

                    st.divider()

                    st.subheader(
                        "Bulk Customer Intelligence Summary"
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Customers",
                        f"{summary['total']:,}"
                    )

                    col2.metric(
                        "Positive Predictions",
                        f"{summary['positive']:,}"
                    )

                    col3.metric(
                        "Negative Predictions",
                        f"{summary['negative']:,}"
                    )

                    st.divider()

                    st.subheader(
                        "Download Customer Intelligence Report"
                    )

                    st.write(
                        "The report contains the original customer "
                        "information, prediction scores, recommendation "
                        "priority, recommended action, reason "
                        "and suggested intervention."
                    )

                    with open(output_path, "rb") as result_file:

                        st.download_button(
                            "⬇️ Download Customer Intelligence Report",
                            data=result_file,
                            file_name=(
                                f"{task}_customer_intelligence.csv"
                            ),
                            mime="text/csv"
                        )

        except Exception as error:

            st.error(
                f"Bulk prediction failed: {error}"
            )

        finally:

            gc.collect()


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Predictive Digital Customer Intelligence Platform | "
    "B.Tech Major Project"
)
