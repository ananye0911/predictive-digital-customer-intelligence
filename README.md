# 📊 Predictive Digital Customer Intelligence Platform

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-FF6F00?style=for-the-badge&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-006600?style=for-the-badge&logoColor=white)

> Understanding customer behaviour, predicting future actions and helping businesses make smarter decisions using Machine Learning.

## 📌 Project Overview

The **Predictive Digital Customer Intelligence Platform** is a machine learning-based application designed to analyse online customer behaviour, predict future purchasing activity and generate personalised business recommendations.

Every time a customer visits an e-commerce website, they generate valuable information through product views, cart additions, browsing sessions and purchases.

This project uses these behavioural patterns to answer three important business questions.

- 🛒 Is the customer likely to show purchase intent?
- 💳 Is the customer likely to complete a purchase?
- 📉 Is the customer likely to become inactive?

Based on these predictions, the platform recommends suitable business actions such as cart reminders, retention campaigns, product recommendations and checkout assistance.

The project combines **Data Engineering, Machine Learning, Predictive Analytics and Business Decision Support** into a single interactive application.

---

## 🎯 Problem Statement

E-commerce businesses interact with thousands of customers every day. However, understanding each customer's intentions and deciding how to engage with them can be challenging.

Common business challenges include:

- Customers browsing products without purchasing.
- Customers abandoning their shopping carts.
- Difficulty identifying potential buyers.
- Customers becoming inactive over time.
- Inefficient marketing campaigns.
- Lack of personalised customer engagement.

This project addresses these challenges by analysing historical customer interactions and using machine learning to identify behavioural patterns that can support business decisions.

---

## 💡 How Does It Work?

Imagine a customer who visits an online shopping website, views 25 products, adds 4 products to their cart and leaves without completing a purchase.

The platform analyses this behaviour and estimates the customer's future activity.

### Example Prediction

| Customer Information | Value |
|---|---:|
| Products Viewed | 25 |
| Add-to-Cart Events | 4 |
| Completed Transactions | 0 |
| Browsing Sessions | 5 |
| Days Since Last Activity | 2 |

### Example Output

| Prediction | Model Score |
|---|---:|
| Purchase Intent | 85% |
| Conversion | 25% |
| Churn Risk | 30% |

### Recommended Business Action

| Category | Recommendation |
|---|---|
| Priority | 🔴 High |
| Action | Purchase Conversion Campaign |
| Reason | Strong purchase intent with a relatively low conversion score |
| Suggested Intervention | Send a cart reminder or offer checkout assistance |

This helps businesses identify customers who may benefit from additional support during their shopping journey.

*The above values are illustrative examples of how the system works.*

---

## 🚀 Key Features

### 🔮 1. Purchase Intent Prediction

Predicts whether a customer is likely to add a product to their cart or complete a purchase within the next **7 days**.

This helps businesses identify customers showing potential buying interest.

### 💳 2. Conversion Prediction

Predicts whether a customer is likely to complete a transaction within the next **7 days**.

This can help businesses prioritise customers who are more likely to purchase.

### 📉 3. Customer Churn Prediction

Predicts whether a customer is likely to show no recorded activity during the next **30 days**.

This helps identify customers who may require re-engagement or retention strategies.

### 👤 4. Individual Customer Prediction

Users can manually enter customer behavioural information through an interactive Streamlit interface and generate predictions for an individual customer.

### 📁 5. Bulk Customer Prediction

The application supports predictions for multiple customers using CSV files.

- Processes customer records in batches.
- Validates input data.
- Generates prediction scores.
- Produces customer-level recommendations.
- Supports downloadable CSV results.
- Uses batches of 1,000 records to manage memory usage.

### 🧠 6. Intelligent Decision Engine

A rule-based decision engine combines customer behaviour and machine learning predictions to generate understandable business recommendations.

Each recommendation includes:

- Priority level
- Recommended action
- Reason for the recommendation
- Suggested business intervention

### 📈 7. Model Comparison and Evaluation

Multiple machine learning algorithms are trained and evaluated using different performance metrics to understand their strengths and limitations.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[RetailRocket E-commerce Dataset] --> B[Data Ingestion]
    B --> C[Data Cleaning and Preprocessing]
    C --> D[Customer Session Analysis]
    D --> E[Feature Engineering]
    E --> F[Temporal Dataset Preparation]
    F --> G[Machine Learning Models]

    G --> H[Logistic Regression]
    G --> I[Random Forest]
    G --> J[XGBoost]

    H --> K[Customer Predictions]
    I --> K
    J --> K

    K --> L[Purchase Intent]
    K --> M[Conversion]
    K --> N[Churn Risk]

    L --> O[Decision Engine]
    M --> O
    N --> O

    O --> P[Business Recommendations]
    P --> Q[Streamlit Dashboard and CSV Reports]
```

The diagram represents the overall project workflow, from raw customer activity to business recommendations.

---

## 📂 Dataset

This project uses the **RetailRocket Recommender System Dataset**, a real-world e-commerce dataset available on Kaggle.

🔗 [View Dataset on Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)

The dataset contains approximately **2.75 million customer interaction events**.

### Customer Events

| Event | Description |
|---|---|
| `view` | Customer views a product |
| `addtocart` | Customer adds a product to their cart |
| `transaction` | Customer completes a purchase |

### Dataset Attributes

| Attribute | Description |
|---|---|
| `timestamp` | Date and time of the customer interaction |
| `visitorid` | Unique customer identifier |
| `event` | Type of customer activity |
| `itemid` | Unique product identifier |
| `transactionid` | Identifier associated with a completed transaction |

The project uses historical interactions to understand customer behaviour and create features for machine learning models.

---

## ⚙️ Data Processing and Feature Engineering

Raw customer events are transformed into meaningful customer-level features.

The data processing workflow includes:

1. Reading historical customer events.
2. Cleaning and validating the data.
3. Converting timestamps into meaningful date and time values.
4. Grouping customer interactions into browsing sessions.
5. Calculating customer behavioural features.
6. Creating prediction labels using future customer activity.
7. Preparing datasets for model training and evaluation.

### 12 Behavioural Features

| Feature | Description |
|---|---|
| `total_events` | Total customer interactions |
| `num_views` | Number of product views |
| `num_addtocart` | Number of cart additions |
| `num_transactions` | Number of transaction events |
| `num_unique_items` | Number of different products interacted with |
| `num_sessions` | Number of browsing sessions |
| `avg_events_per_session` | Average interactions per session |
| `avg_session_duration_sec` | Average session duration in seconds |
| `view_to_cart_rate` | Relationship between product views and cart additions |
| `cart_to_purchase_rate` | Relationship between cart additions and purchases |
| `active_days` | Number of days with customer activity |
| `recency_days` | Time since the customer's most recent activity |

These features help the models understand customer engagement, shopping frequency, purchasing behaviour and inactivity.

---

## ⏳ Time-Based Prediction Strategy

The project includes a temporal machine learning pipeline that uses past customer behaviour to predict future activity.

| Time Window | Purpose |
|---|---|
| Previous 30 Days | Customer behaviour observation |
| Next 7 Days | Purchase intent prediction |
| Next 7 Days | Conversion prediction |
| Next 30 Days | Churn risk prediction |

```text
         Historical Activity              Future Activity
                │                                │
  ◄─────────────┼─────────────►│◄────────────────┼──────────►
                               │
     Previous 30 Days      Cutoff Date
                               │
                               ├── Next 7 Days  → Purchase Intent
                               ├── Next 7 Days  → Conversion
                               └── Next 30 Days → Churn Risk
```

Time-based evaluation helps simulate how a prediction system would operate in a real business environment and reduces the risk of using future information when making predictions.

---

## 🤖 Machine Learning Models

Three machine learning algorithms are implemented and compared across the prediction tasks.

| Algorithm | Description | Strength |
|---|---|---|
| Logistic Regression | A statistical classification algorithm | Simple and interpretable |
| Random Forest | Combines multiple decision trees | Captures complex behavioural patterns |
| XGBoost | Builds decision trees sequentially to improve predictions | Effective for structured tabular data |

Each algorithm can be applied to the three prediction tasks, providing nine model and task combinations.

### Model Development Techniques

- Data preprocessing
- Missing value handling
- Feature scaling where applicable
- Time-based training and evaluation
- Classification threshold optimisation
- Model comparison
- Model persistence using Joblib
- Class imbalance-aware evaluation

---

## 📊 Model Evaluation and Results

The project evaluates models using multiple performance metrics to understand how effectively they identify customers with different behavioural outcomes.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| Precision | Measures how many positive predictions are correct |
| Recall | Measures how many actual positive cases are identified |
| F1 Score | Balances precision and recall |
| ROC-AUC | Measures how well the model ranks positive and negative cases |
| PR-AUC / Average Precision | Evaluates positive-class ranking in imbalanced datasets |
| Confusion Matrix | Summarises correct and incorrect classifications |

### Purchase Intent Model Comparison

The following results are taken from the included [purchase model comparison report](purchase_model_comparison.csv).

| Model | Precision | Recall | F1 Score | Average Precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 3.68% | 23.90% | 0.0638 | 0.0453 | **0.8362** |
| Random Forest | 4.13% | 24.30% | 0.0706 | 0.0697 | 0.7852 |
| XGBoost | **4.61%** | **27.49%** | **0.0789** | **0.1328** | 0.8144 |

### Key Observations

- XGBoost achieved the highest precision, recall, F1 score and average precision in this comparison.
- Logistic Regression achieved the highest ROC-AUC score.
- The purchase intent dataset is highly imbalanced, making positive customer identification challenging.
- Further improvements are needed to reduce false positives and improve recall.

### Additional Evaluation Approaches

The repository also includes scripts for:

- **Single-Date Evaluation** — Evaluating predictions at a specific point in time.
- **Top-K Evaluation** — Measuring performance among the highest-ranked customers.
- **Unique Customer Evaluation** — Examining performance at the individual customer level.
- **Model Comparison** — Comparing prediction performance across different algorithms.

These evaluation approaches help assess the practical usefulness of the models for customer targeting.

---

## 🧠 Business Decision Engine

The decision engine translates model predictions and observed customer behaviour into actionable recommendations.

| Customer Behaviour | Recommended Action |
|---|---|
| High churn risk | Customer retention campaign |
| High purchase intent with low conversion | Purchase conversion campaign |
| High conversion likelihood | Conversion follow-up |
| Cart additions without purchases | Cart abandonment recovery |
| High browsing activity | Product engagement campaign |
| Extended inactivity | Customer re-engagement |
| General browsing activity | Personalised product discovery |

### Priority Levels

| Priority | Meaning |
|---|---|
| 🔴 High | Customer may require immediate attention |
| 🟠 Medium | Customer may benefit from targeted engagement |
| 🟢 Low | Customer can receive general recommendations |

The decision engine provides suggestions for business users to review. Marketing campaigns and customer communications are not automatically executed.

---

## 🖥️ Application Interface

The interactive application is developed using **Streamlit** and contains three main sections.

### 🏠 Dashboard Overview

Provides an introduction to the platform, available prediction tasks and business decision-support capabilities.

### 👤 Customer Prediction

Allows users to:

- Select a prediction task.
- Choose a machine learning algorithm.
- Enter customer behaviour details.
- Generate prediction scores.
- View classification results.
- Receive business recommendations.

### 📁 Bulk CSV Prediction

Allows users to:

- Select a CSV file from the project directory.
- Preview customer data.
- Validate required behavioural features.
- Process multiple customer records.
- Generate predictions and recommendations.
- Download the results as a CSV file.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, XGBoost |
| Data Processing | Pandas, NumPy |
| Web Application | Streamlit |
| Model Storage | Joblib |
| Data Storage | CSV, Parquet |
| Data Analysis | Behavioural Analytics, Temporal Analysis |
| Decision Support | Rule-Based Recommendation Engine |
| Version Control | Git, GitHub |

---

## 📁 Project Structure

```text
predictive-digital-customer-intelligence/
│
├── app.py
├── app_backup_before_bulk_recommendations.py
├── pipeline.py
├── retailrocket_temporal_training_pipeline.py
├── improved_model_experiment.py
├── decision_engine.py
│
├── compare_purchase_models.py
├── single_date_evaluation.py
├── top_k_evaluation.py
├── unique_customer_evaluation.py
│
├── sample_customers.csv
├── purchase_intent_predictions_1.csv
├── purchase_model_comparison.csv
│
└── README.md
```

### File Descriptions

| File | Purpose |
|---|---|
| [`app.py`](app.py) | Main Streamlit application |
| [`pipeline.py`](pipeline.py) | Data ingestion, cleaning and feature engineering |
| [`retailrocket_temporal_training_pipeline.py`](retailrocket_temporal_training_pipeline.py) | Time-based dataset preparation and model training |
| [`improved_model_experiment.py`](improved_model_experiment.py) | Improved model training and threshold optimisation |
| [`decision_engine.py`](decision_engine.py) | Generates explainable business recommendations |
| [`compare_purchase_models.py`](compare_purchase_models.py) | Compares purchase intent models |
| [`single_date_evaluation.py`](single_date_evaluation.py) | Evaluates model performance on a specific date |
| [`top_k_evaluation.py`](top_k_evaluation.py) | Evaluates top-ranked customer predictions |
| [`unique_customer_evaluation.py`](unique_customer_evaluation.py) | Evaluates predictions for unique customers |
| [`sample_customers.csv`](sample_customers.csv) | Sample dataset containing 1,000 customer records |
| [`purchase_intent_predictions_1.csv`](purchase_intent_predictions_1.csv) | Sample purchase intent prediction output |
| [`purchase_model_comparison.csv`](purchase_model_comparison.csv) | Model performance comparison results |

---

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ananye0911/predictive-digital-customer-intelligence.git
```

### 2. Navigate to the Project Directory

```bash
cd predictive-digital-customer-intelligence
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**Windows PowerShell**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install streamlit pandas numpy scikit-learn xgboost joblib pyarrow
```

### 5. Prepare the Dataset

Download the RetailRocket dataset from Kaggle and place the extracted events file in the following directory.

```text
data/
└── raw/
    └── events.csv
```

To run the feature engineering demonstration:

```bash
python pipeline.py
```

To process the complete dataset:

```bash
python pipeline.py --max-records 0
```

### 6. Prepare the Machine Learning Models

The Streamlit application expects trained model files inside the `models_improved` directory.

```text
models_improved/
├── purchase_intent_logistic_regression.joblib
├── purchase_intent_random_forest.joblib
├── purchase_intent_xgboost.joblib
├── conversion_logistic_regression.joblib
├── conversion_random_forest.joblib
├── conversion_xgboost.joblib
├── churn_logistic_regression.joblib
├── churn_random_forest.joblib
└── churn_xgboost.joblib
```

The improved training script requires three prepared datasets.

```text
prepared_improved_data/
├── fit_data.parquet
├── validation_data.parquet
└── test_data.parquet
```

Once these datasets are available, run:

```bash
python improved_model_experiment.py
```

> **Important:** The current repository contains the application source code, training scripts, sample customer data and evaluation results. The trained model files and prepared training datasets are not included. The improved data splits must be prepared separately before training. Prediction features require the corresponding trained model files.

### 7. Launch the Application

```bash
python -m streamlit run app.py
```

Open the local address displayed in the terminal, usually:

```text
http://localhost:8501
```

---

## 📋 Sample Data and Outputs

The repository includes sample files that demonstrate the expected input and output formats.

| File | Records | Description |
|---|---:|---|
| [Sample Customers](sample_customers.csv) | 1,000 | Customer behavioural features and labels |
| [Purchase Intent Predictions](purchase_intent_predictions_1.csv) | 1,000 | Example prediction scores and classification results |
| [Model Comparison](purchase_model_comparison.csv) | 3 | Performance results for three machine learning algorithms |

These files make it possible to explore the project inputs and results without running the complete training pipeline.

---

## 💼 Business Applications

The platform can support several e-commerce and digital marketing activities.

| Business Area | Potential Application |
|---|---|
| Customer Retention | Identify customers at risk of becoming inactive |
| Targeted Marketing | Prioritise customers showing buying interest |
| Sales Optimisation | Identify potential conversion opportunities |
| Cart Recovery | Identify customers who leave products in their cart |
| Customer Engagement | Suggest relevant engagement strategies |
| Marketing Analytics | Analyse customer behaviour and campaign targeting |
| Customer Relationship Management | Support personalised customer interactions |

The effectiveness of these strategies would need to be validated through real-world business experiments.

---

## 🧩 Challenges Addressed

- Processing large volumes of customer interaction data.
- Converting raw events into meaningful customer features.
- Handling highly imbalanced classification problems.
- Reducing temporal data leakage.
- Selecting suitable classification thresholds.
- Comparing multiple machine learning algorithms.
- Managing memory usage during bulk predictions.
- Converting technical predictions into understandable business recommendations.

---

## 🔮 Future Enhancements

- [ ] Deploy the application on a cloud platform.
- [ ] Integrate real-time customer event streaming.
- [ ] Add interactive customer analytics dashboards.
- [ ] Implement SHAP-based model explanations.
- [ ] Integrate SQL databases for customer data management.
- [ ] Improve model precision and recall.
- [ ] Add automated model retraining.
- [ ] Implement customer segmentation using clustering.
- [ ] Develop REST APIs for external integration.
- [ ] Add model monitoring and data drift detection.
- [ ] Introduce automated testing and reproducible training workflows.
- [ ] Evaluate recommendation effectiveness using A/B testing.

---

## 📚 Key Learning Outcomes

This project demonstrates practical experience in:

- Python programming
- Data engineering and preprocessing
- Exploratory data analysis
- Customer behavioural analytics
- Feature engineering
- Supervised machine learning
- Classification and predictive modelling
- Time-based model validation
- Imbalanced dataset handling
- Model evaluation and optimisation
- Streamlit application development
- Business intelligence and decision support
- Large-scale batch data processing

---

## 🏁 Conclusion

The Predictive Digital Customer Intelligence Platform demonstrates how customer interaction data can be transformed into meaningful predictions and practical business recommendations.

By combining behavioural analytics, machine learning and a rule-based decision engine, the project provides a framework for understanding customer intentions, identifying potential purchases and recognising customers at risk of becoming inactive.

It demonstrates the complete journey from raw e-commerce events to data-driven decision support.

---

## 👩‍💻 Author

**Ananya D**

[![GitHub](https://img.shields.io/badge/GitHub-ananye0911-181717?style=for-the-badge&logo=github)](https://github.com/ananye0911)

---

## 🙏 Acknowledgements

- [RetailRocket](https://retailrocket.net/) for the e-commerce dataset.
- [Kaggle](https://www.kaggle.com/) for hosting the dataset.
- [Scikit-learn](https://scikit-learn.org/) for machine learning tools.
- [XGBoost](https://xgboost.readthedocs.io/) for gradient boosting.
- [Streamlit](https://streamlit.io/) for interactive application development.

---

⭐ If you find this project useful, consider giving it a star!
