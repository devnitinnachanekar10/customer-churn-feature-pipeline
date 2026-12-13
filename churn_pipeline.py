import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectPercentile, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_engineering import CustomerFeatureEngineer


def generate_customer_churn_data(n_customers: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    snapshot_date = pd.Timestamp("2026-12-01")

    tenure_months = rng.integers(1, 60, size=n_customers)
    num_transactions = rng.poisson(lam=np.clip(tenure_months * 0.45, 1, 30), size=n_customers) + 1
    avg_order = rng.lognormal(mean=4.1, sigma=0.55, size=n_customers)
    total_spend = np.round(num_transactions * avg_order, 2)

    support_tickets = rng.poisson(lam=1.8, size=n_customers)
    days_since_last_tx = rng.integers(1, 120, size=n_customers)
    days_since_last_support = rng.integers(1, 150, size=n_customers)
    days_since_last_interaction = np.minimum(days_since_last_tx, days_since_last_support)

    contract_type = rng.choice(["Month-to-Month", "One-Year", "Two-Year"], size=n_customers, p=[0.55, 0.25, 0.20])
    region = rng.choice(["West", "East", "Central", "South"], size=n_customers)
    age = rng.integers(19, 70, size=n_customers)
    monthly_fee = np.round(rng.uniform(25.0, 140.0, size=n_customers), 2)

    logit = (
        -1.4
        + 0.022 * days_since_last_interaction
        + 0.22 * support_tickets
        - 0.03 * tenure_months
        - 0.0004 * total_spend
        + np.where(contract_type == "Month-to-Month", 0.9, -0.5)
    )
    prob_churn = 1.0 / (1.0 + np.exp(-logit))
    churn = rng.binomial(n=1, p=prob_churn, size=n_customers)

    return pd.DataFrame({
        "customer_id": [f"CUST-{10000 + i}" for i in range(n_customers)],
        "age": age,
        "region": region,
        "contract_type": contract_type,
        "tenure_months": tenure_months,
        "monthly_fee": monthly_fee,
        "num_transactions": num_transactions,
        "total_spend": total_spend,
        "support_tickets": support_tickets,
        "days_since_last_tx": days_since_last_tx,
        "days_since_last_support": days_since_last_support,
        "days_since_last_interaction": days_since_last_interaction,
        "snapshot_date": snapshot_date.strftime("%Y-%m-%d"),
        "churn": churn,
    })


def build_pipeline() -> Pipeline:
    numeric_features = [
        "age",
        "tenure_months",
        "monthly_fee",
        "num_transactions",
        "total_spend",
        "support_tickets",
        "days_since_last_interaction",
        "avg_transaction_value",
        "interaction_frequency",
        "spend_per_tenure_month",
        "support_to_tx_ratio",
    ]
    categorical_features = ["region", "contract_type"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    feature_selector = SelectPercentile(score_func=mutual_info_classif, percentile=80)
    classifier = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )

    return Pipeline(steps=[
        ("feature_engineering", CustomerFeatureEngineer()),
        ("preprocessor", preprocessor),
        ("feature_selection", feature_selector),
        ("classifier", classifier),
    ])


def main(model_out: str = "churn_pipeline.joblib") -> None:
    df = generate_customer_churn_data()
    drop_cols = [c for c in ["customer_id", "snapshot_date", "churn"] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df["churn"].astype(int)

    print(f"Dataset shape: {X.shape} | Churn rate: {y.mean():.2%}")

    pipeline = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring={"roc_auc": "roc_auc", "f1": "f1"},
        return_train_score=False,
    )

    auc_scores = cv_results["test_roc_auc"]
    f1_scores = cv_results["test_f1"]

    print("\n=== 5-Fold Stratified Cross-Validation Results ===")
    print(f"ROC AUC  : {auc_scores.mean():.4f} +/- {auc_scores.std():.4f}")
    print(f"F1 Score : {f1_scores.mean():.4f} +/- {f1_scores.std():.4f}")

    pipeline.fit(X, y)
    joblib.dump(pipeline, model_out)
    print(f"\nSaved trained pipeline to '{model_out}'.")


if __name__ == "__main__":
    main()
