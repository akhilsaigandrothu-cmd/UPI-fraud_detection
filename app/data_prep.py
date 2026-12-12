from pathlib import Path
import kagglehub
import numpy as np
import pandas as pd

dataset_dir = Path(kagglehub.dataset_download("ealaxi/paysim1"))

csv_files = list(dataset_dir.glob("*.csv"))
if not csv_files:
    raise FileNotFoundError(f"No CSV found in {dataset_dir}")
csv_path = csv_files[0]

needed_cols = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
]

df = pd.read_csv(csv_path, usecols=needed_cols)

# Clean missing values first
df = df.dropna().reset_index(drop=True)

# Sort by sender and time before computing past-only history features
df = df.sort_values(["nameOrig", "step"]).reset_index(drop=True)

# Time features from step
df["hour"] = df["step"] % 24
df["day"] = (df["step"] // 24) % 7
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
df["is_night_txn"] = ((df["hour"] >= 23) | (df["hour"] <= 5)).astype(int)

# Destination and balance features
df["is_merchant_dest"] = df["nameDest"].str.startswith("M").astype(int)
df["sender_balance_diff"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["receiver_balance_diff"] = df["newbalanceDest"] - df["oldbalanceDest"]

eps = 1e-5
df["amount_to_old_balance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + eps)
df["orig_balance_zero"] = (df["oldbalanceOrg"] == 0).astype(int)


def past_window_counts(steps: pd.Series, window_hours: int) -> pd.Series:
    arr = steps.to_numpy()
    left = np.searchsorted(arr, arr - window_hours, side="left")
    right = np.searchsorted(arr, arr, side="left")
    return pd.Series(right - left, index=steps.index)


# Past-only velocity and behavioral features
df["txn_count_1h"] = (
    df.groupby("nameOrig", sort=False)["step"]
    .transform(lambda s: past_window_counts(s, 1))
    .astype(int)
)

df["txn_count_24h"] = (
    df.groupby("nameOrig", sort=False)["step"]
    .transform(lambda s: past_window_counts(s, 24))
    .astype(int)
)

past_avg_amt = df.groupby("nameOrig", sort=False)["amount"].transform(
    lambda s: s.shift(1).expanding().mean()
)
df["amount_vs_user_avg_ratio"] = (df["amount"] / (past_avg_amt + eps)).fillna(1.0)

df["is_new_receiver"] = (
    df.groupby(["nameOrig", "nameDest"], sort=False).cumcount() == 0
).astype(int)

# Slice subset for faster experimentation
df = df.iloc[:200_000]

# Drop raw IDs and step now that derived features are built
df = df.drop(columns=["nameOrig", "step", "nameDest"])

# #9: One-hot encode transaction type (drops raw 'type' automatically)
df = pd.get_dummies(df, columns=["type"], prefix="type", dtype=int)