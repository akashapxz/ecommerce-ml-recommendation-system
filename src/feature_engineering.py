import pandas as pd


def create_features(df):
    df = df.copy()

    df["is_good_review"] = (df["review_score"] >= 4).astype(int)

    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    df["order_hour"] = df["order_purchase_timestamp"].dt.hour

    df = df.dropna()

    return df