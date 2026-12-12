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

# Sort by sender and time before computing sender-level past-only history features
df = df.sort_values(["nameOrig", "step"]).reset_index(drop=True)

# Time & calendar features from step
df["hour"] = df["step"] % 24
df["day"] = (df["step"] // 24) % 7
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
df["is_night_txn"] = ((df["hour"] >= 23) | (df["hour"] <= 5)).astype(int)
df["is_weekend"] = df["day"].isin([5, 6]).astype(int)

# Destination, balance, and amount features
df["is_merchant_dest"] = df["nameDest"].str.startswith("M").astype(int)
df["sender_balance_diff"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["receiver_balance_diff"] = df["newbalanceDest"] - df["oldbalanceDest"]

eps = 1e-5
df["amount_to_old_balance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + eps)
df["orig_balance_zero"] = (df["oldbalanceOrg"] == 0).astype(int)
df["log_amount"] = np.log1p(df["amount"])
df["is_round_amount"] = ((df["amount"] > 0) & (df["amount"] % 500 == 0)).astype(int)


def past_window_counts(steps: pd.Series, window_hours: int) -> pd.Series:
    arr = steps.to_numpy()
    left = np.searchsorted(arr, arr - window_hours, side="left")
    right = np.searchsorted(arr, arr, side="left")
    return pd.Series(right - left, index=steps.index)


def past_window_sums(
    steps: pd.Series, amounts: pd.Series, window_hours: int
) -> pd.Series:
    step_arr = steps.to_numpy()
    amt_arr = amounts.to_numpy()
    prefix = np.concatenate(([0.0], np.cumsum(amt_arr)))
    left = np.searchsorted(step_arr, step_arr - window_hours, side="left")
    right = np.searchsorted(step_arr, step_arr, side="left")
    return pd.Series(prefix[right] - prefix[left], index=steps.index)


def past_same_amount_window_counts(
    steps: pd.Series, amounts: pd.Series, window_hours: int
) -> pd.Series:
    step_arr = steps.to_numpy()
    amt_arr = amounts.to_numpy()
    out = np.zeros(len(step_arr), dtype=int)

    seen_indices_by_amt: dict[float, list[int]] = {}
    for i, (st, amt) in enumerate(zip(step_arr, amt_arr)):
        prev_idxs = seen_indices_by_amt.get(amt)
        if prev_idxs:
            cutoff = st - window_hours
            out[i] = sum(1 for j in prev_idxs if step_arr[j] >= cutoff)
        seen_indices_by_amt.setdefault(amt, []).append(i)

    return pd.Series(out, index=steps.index)


def past_unique_senders_window_counts(
    steps: pd.Series, senders: pd.Series, window_hours: int
) -> pd.Series:
    step_arr = steps.to_numpy()
    sender_arr = senders.to_numpy()
    out = np.zeros(len(step_arr), dtype=int)

    seen_steps_by_sender: dict[str, list[int]] = {}
    for i, (st, snd) in enumerate(zip(step_arr, sender_arr)):
        cutoff = st - window_hours
        left = np.searchsorted(step_arr, cutoff, side="left")
        right = i
        if right > left:
            recent_senders = set(sender_arr[left:right])
            out[i] = len(recent_senders)
        seen_steps_by_sender.setdefault(snd, []).append(st)

    return pd.Series(out, index=steps.index)


# #18: Prior transactions by this sender before current row
df["sender_prior_txn_count"] = df.groupby("nameOrig", sort=False).cumcount()

# Past-only velocity and behavioral features (per sender)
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

amt_sum_1h = []
amt_sum_24h = []
for _, grp in df.groupby("nameOrig", sort=False):
    amt_sum_1h.append(past_window_sums(grp["step"], grp["amount"], 1))
    amt_sum_24h.append(past_window_sums(grp["step"], grp["amount"], 24))

df["amount_sum_1h"] = pd.concat(amt_sum_1h).sort_index().astype(float)
df["amount_sum_24h"] = pd.concat(amt_sum_24h).sort_index().astype(float)

df["time_since_last_txn"] = (
    df.groupby("nameOrig", sort=False)["step"]
    .diff()
    .fillna(999.0)
    .astype(float)
)

repeat_amt_24h = []
for _, grp in df.groupby("nameOrig", sort=False):
    repeat_amt_24h.append(
        past_same_amount_window_counts(grp["step"], grp["amount"], 24)
    )

df["rapid_repeat_same_amount_count"] = (
    pd.concat(repeat_amt_24h).sort_index().astype(int)
)

past_count_amt = df.groupby("nameOrig", sort=False)["amount"].transform(
    lambda s: s.shift(1).expanding().count()
)
past_avg_amt = df.groupby("nameOrig", sort=False)["amount"].transform(
    lambda s: s.shift(1).expanding().mean()
)
past_std_amt = (
    df.groupby("nameOrig", sort=False)["amount"]
    .transform(lambda s: s.shift(1).expanding().std())
    .fillna(0.0)
)
df["amount_vs_user_avg_ratio"] = (df["amount"] / (past_avg_amt + eps)).fillna(1.0)

raw_zscore = (df["amount"] - past_avg_amt.fillna(df["amount"])) / (past_std_amt + eps)
df["amount_zscore_user"] = np.where(past_count_amt >= 2, raw_zscore, 0.0)

# Sort chronologically by step for receiver & type-specific history
df = df.sort_values("step").reset_index(drop=True)

df["is_new_receiver"] = (
    df.groupby(["nameOrig", "nameDest"], sort=False).cumcount() == 0
).astype(int)

# #17: First time paying this receiver using this transaction type
df["is_new_receiver_for_txn_type"] = (
    df.groupby(["nameOrig", "nameDest", "type"], sort=False).cumcount() == 0
).astype(int)

# #16: Receiver activity & distinct incoming senders in past 24h
df["receiver_txn_count_24h"] = (
    df.groupby("nameDest", sort=False)["step"]
    .transform(lambda s: past_window_counts(s, 24))
    .astype(int)
)

recv_in_deg_24h = []
for _, grp in df.groupby("nameDest", sort=False):
    recv_in_deg_24h.append(
        past_unique_senders_window_counts(grp["step"], grp["nameOrig"], 24)
    )
df["receiver_in_degree_24h"] = pd.concat(recv_in_deg_24h).sort_index().astype(int)

# #20: Context / channel placeholders (PaySim doesn't include raw device/GPS/collect fields;
# use 0 defaults here and populate from real/simulated UPI logs when available)
df["is_collect_request"] = df["type"].astype(str).str.upper().eq("COLLECT").astype(int)
df["is_new_device"] = 0
df["is_unusual_location"] = 0

# Slice subset for faster experimentation
df = df.iloc[:200_000]

# Drop raw IDs and step now that derived features are built
df = df.drop(columns=["nameOrig", "step", "nameDest"])

# #9: One-hot encode transaction type (drops raw 'type' automatically)
df = pd.get_dummies(df, columns=["type"], prefix="type", dtype=int)