import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CustomerFeatureEngineer(BaseEstimator, TransformerMixin):
    """Engineer behavioral and engagement features from raw customer records."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        tx_count = np.maximum(df["num_transactions"].astype(float), 1.0)
        tenure = np.maximum(df["tenure_months"].astype(float), 1.0)

        df["avg_transaction_value"] = df["total_spend"].astype(float) / tx_count
        if "days_since_last_interaction" not in df.columns:
            df["days_since_last_interaction"] = np.minimum(
                df["days_since_last_tx"].astype(float),
                df["days_since_last_support"].astype(float),
            )
        else:
            df["days_since_last_interaction"] = df["days_since_last_interaction"].astype(float)

        df["interaction_frequency"] = (
            df["num_transactions"].astype(float) + df["support_tickets"].astype(float)
        ) / tenure
        df["spend_per_tenure_month"] = df["total_spend"].astype(float) / tenure
        df["support_to_tx_ratio"] = df["support_tickets"].astype(float) / tx_count
        return df
