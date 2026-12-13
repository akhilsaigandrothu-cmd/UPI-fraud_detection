
import pandas as pd
import numpy as np

def engineer_features(df):

    df = df.copy()

    # 1. Sender balance change
    df["sender_change"] = (
        df["sender_before"] - df["sender_after"]
    )

    # 2. Receiver balance change
    df["receiver_change"] = (
        df["receiver_after"] - df["receiver_before"]
    )

    # 3. Balance inconsistencies
    df["sender_balance_error"] = (
        df["amount"] - df["sender_change"]
    )

    df["receiver_balance_error"] = (
        df["receiver_change"] - df["amount"]
    )

    # 4. Night transaction indicator
    df["is_night"] = (
        (df["hour"] >= 0) & (df["hour"] <= 5)
    ).astype(int)

    # 5. Amount relative to sender balance
    df["amount_ratio"] = (
        df["amount"] /
        df["sender_before"].replace(0, np.nan)
    )

    df["amount_ratio"] = df["amount_ratio"].fillna(0)

    return df
def validate_transactions(df):
    df = df.copy()

    df["validation_issues"] = ""

    # Missing values
    required_columns = [
        "amount",
        "hour",
        "sender_before",
        "sender_after",
        "receiver_before",
        "receiver_after"
    ]

    for col in required_columns:
        mask = df[col].isna()
        df.loc[mask, "validation_issues"] += f"Missing {col}; "

    # Negative transaction amounts
    df.loc[df["amount"] < 0, "validation_issues"] += "Negative amount; "

    # Invalid transaction hours
    df.loc[
        ~df["hour"].between(0, 23),
        "validation_issues"
    ] += "Invalid hour; "

    # Negative balances
    balance_columns = [
        "sender_before",
        "sender_after",
        "receiver_before",
        "receiver_after"
    ]

    for col in balance_columns:
        df.loc[df[col] < 0, "validation_issues"] += f"Negative {col}; "

    df["is_valid"] = df["validation_issues"] == ""

    return df