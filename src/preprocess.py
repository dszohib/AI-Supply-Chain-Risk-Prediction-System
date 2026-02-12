import pandas as pd

def preprocess_data(df: pd.DataFrame):
    # Convert date column to datetime
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Extract date features
    df["day"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year

    # Drop original date column
    df.drop(columns=["date"], inplace=True)

    # Fill missing values
    df.fillna(0, inplace=True)

    return df
