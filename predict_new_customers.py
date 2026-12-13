import joblib
import pandas as pd

from feature_engineering import CustomerFeatureEngineer  # noqa: F401


def main(model_path: str = "churn_pipeline.joblib") -> None:
    pipeline = joblib.load(model_path)

    new_customers = pd.DataFrame([
        {
            "age": 28,
            "region": "West",
            "contract_type": "Month-to-Month",
            "tenure_months": 3,
            "monthly_fee": 95.0,
            "num_transactions": 2,
            "total_spend": 140.0,
            "support_tickets": 5,
            "days_since_last_interaction": 74,
        },
        {
            "age": 45,
            "region": "East",
            "contract_type": "Two-Year",
            "tenure_months": 36,
            "monthly_fee": 60.0,
            "num_transactions": 24,
            "total_spend": 2650.0,
            "support_tickets": 0,
            "days_since_last_interaction": 4,
        },
    ])

    churn_probs = pipeline.predict_proba(new_customers)[:, 1]
    preds = pipeline.predict(new_customers)

    output = new_customers[["age", "contract_type", "tenure_months", "days_since_last_interaction"]].copy()
    output["churn_probability"] = churn_probs.round(4)
    output["predicted_churn"] = preds

    print("=== Predictions on New Customer Records ===")
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
