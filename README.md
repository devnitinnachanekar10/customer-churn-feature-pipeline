# Custom Feature Engineering Pipeline for Customer Churn Prediction

## Objective
Build a modular, reproducible feature engineering and machine learning pipeline for customer churn prediction using **scikit-learn** (`CustomerFeatureEngineer`, `ColumnTransformer`, `SelectPercentile`, and `GradientBoostingClassifier`), evaluate it using **5-fold stratified cross-validation**, persist it with `joblib`, and run inference on new customer records.

---

## Engineered Features
From raw demographic, transactional, and support interaction fields, `feature_engineering.py` creates:
* `avg_transaction_value` — total spend divided by transaction count
* `days_since_last_interaction` — recency of last customer engagement
* `interaction_frequency` — combined transactions and support tickets per tenure month
* `spend_per_tenure_month` & `support_to_tx_ratio` — rate and support-friction ratios

---

## Evaluation & Inference Results
* **Dataset:** `1,500` customer records (`30.87%` churn rate)
* **5-Fold Stratified Cross-Validation:**
  * **ROC AUC:** `0.7709 +/- 0.0302`
  * **F1 Score:** `0.5183 +/- 0.0469`
* **New Customer Scoring (`predict_new_customers.py`):** Reloads `churn_pipeline.joblib` and outputs churn probabilities and binary churn predictions.

---

## How to Run
```bash
python churn_pipeline.py
python predict_new_customers.py
