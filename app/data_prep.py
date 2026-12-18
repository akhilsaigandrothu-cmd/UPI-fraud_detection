from pathlib import Path
import time
import kagglehub
import numpy as np
import pandas as pd

t0 = time.perf_counter()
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
df = df.dropna().reset_index(drop=True)

# Optional fast mode for experimentation:
# Sort by step first and take 200k rows so feature computation stays fast.
# Set FAST_SLICE = False when you want full-dataset past-only history.
FAST_SLICE = True
if FAST_SLICE:
    df = df.sort_values("step").reset_index(drop=True).iloc[:200_000].copy()

df["_row_id"] = np.arange(len(df), dtype=np.int64)
print(f"Loaded & prepared rows ({len(df)}) in {time.perf_counter() - t0:.2f}s")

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


def _group_slices(group_arr: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) index pairs for contiguous runs in a sorted group array."""
    n = len(group_arr)
    if n == 0:
        return []
    change_idx = np.flatnonzero(group_arr[1:] != group_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))
    return list(zip(starts.tolist(), ends.tolist()))


def compute_past_window_stats(
    df_sorted: pd.DataFrame,
    group_col: str,
    window_hours: int,
    include_amount_sum: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute strictly past counts (and optional amount sums) in [step - window_hours, step)."""
    groups = df_sorted[group_col].to_numpy()
    steps = df_sorted["step"].to_numpy()
    amounts = df_sorted["amount"].to_numpy(dtype=np.float64) if include_amount_sum else None

    n = len(df_sorted)
    counts = np.zeros(n, dtype=np.int64)
    sums = np.zeros(n, dtype=np.float64) if include_amount_sum else None

    for start, end in _group_slices(groups):
        g_steps = steps[start:end]
        left = np.searchsorted(g_steps, g_steps - window_hours, side="left")
        right = np.arange(end - start)
        counts[start:end] = right - left

        if include_amount_sum and amounts is not None and sums is not None:
            g_amt = amounts[start:end]
            prefix = np.concatenate(([0.0], np.cumsum(g_amt)))
            sums[start:end] = prefix[right] - prefix[left]

    return counts, sums


def compute_past_same_amount_counts(
    df_sorted: pd.DataFrame, group_col: str, window_hours: int
) -> np.ndarray:
    """Count strictly earlier rows in same group with exact same amount in [step - window_hours, step)."""
    groups = df_sorted[group_col].to_numpy()
    steps = df_sorted["step"].to_numpy()
    amounts = df_sorted["amount"].to_numpy()
    out = np.zeros(len(df_sorted), dtype=np.int64)

    for start, end in _group_slices(groups):
        g_steps = steps[start:end]
        g_amt = amounts[start:end]

        # Group local indices by exact amount (only amounts appearing >= 2 times can have prior matches)
        amt_positions: dict[float, list[int]] = {}
        for local_i, amt in enumerate(g_amt):
            amt_positions.setdefault(amt, []).append(local_i)

        for pos_list in amt_positions.values():
            if len(pos_list) < 2:
                continue
            left_ptr = 0
            for idx_in_list, cur_pos in enumerate(pos_list):
                cutoff = g_steps[cur_pos] - window_hours
                while left_ptr < idx_in_list and g_steps[pos_list[left_ptr]] < cutoff:
                    left_ptr += 1
                out[start + cur_pos] = idx_in_list - left_ptr

    return out


def compute_past_unique_senders(
    df_sorted: pd.DataFrame, dest_col: str, sender_col: str, window_hours: int
) -> np.ndarray:
    """Count distinct senders hitting dest_col in [step - window_hours, step) using a sliding window."""
    dests = df_sorted[dest_col].to_numpy()
    steps = df_sorted["step"].to_numpy()
    senders = df_sorted[sender_col].to_numpy()
    out = np.zeros(len(df_sorted), dtype=np.int64)

    for start, end in _group_slices(dests):
        g_steps = steps[start:end]
        g_senders = senders[start:end]
        left_ptr = 0
        freq: dict[object, int] = {}

        for right_ptr in range(len(g_steps)):
            cutoff = g_steps[right_ptr] - window_hours
            while left_ptr < right_ptr and g_steps[left_ptr] < cutoff:
                old_s = g_senders[left_ptr]
                new_cnt = freq[old_s] - 1
                if new_cnt == 0:
                    del freq[old_s]
                else:
                    freq[old_s] = new_cnt
                left_ptr += 1

            out[start + right_ptr] = len(freq)
            cur_s = g_senders[right_ptr]
            freq[cur_s] = freq.get(cur_s, 0) + 1

    return out


# --- Sender-level past-only features ---
t1 = time.perf_counter()
df = df.sort_values(["nameOrig", "step", "_row_id"]).reset_index(drop=True)

sender_arr = df["nameOrig"].to_numpy()
step_arr = df["step"].to_numpy()
amt_arr = df["amount"].to_numpy(dtype=np.float64)

# Prior transaction count & time since last transaction per sender
prior_cnt = np.zeros(len(df), dtype=np.int64)
dt_arr = np.full(len(df), 999.0, dtype=np.float64)
for start, end in _group_slices(sender_arr):
    prior_cnt[start:end] = np.arange(end - start, dtype=np.int64)
    if end - start > 1:
        dt_arr[start + 1 : end] = (step_arr[start + 1 : end] - step_arr[start : end - 1]).astype(
            np.float64
        )

df["sender_prior_txn_count"] = prior_cnt
df["time_since_last_txn"] = dt_arr

cnt_1h, sum_1h = compute_past_window_stats(df, "nameOrig", 1, include_amount_sum=True)
cnt_24h, sum_24h = compute_past_window_stats(df, "nameOrig", 24, include_amount_sum=True)
df["txn_count_1h"] = cnt_1h
df["txn_count_24h"] = cnt_24h
df["amount_sum_1h"] = sum_1h
df["amount_sum_24h"] = sum_24h

df["rapid_repeat_same_amount_count"] = compute_past_same_amount_counts(df, "nameOrig", 24)

# Past-only expanding mean, count, and sample std per sender
past_count_amt = np.zeros(len(df), dtype=np.int64)
past_avg_amt = np.full(len(df), np.nan, dtype=np.float64)
past_std_amt = np.zeros(len(df), dtype=np.float64)

for start, end in _group_slices(sender_arr):
    g_amt = amt_arr[start:end]
    m = len(g_amt)
    if m <= 1:
        continue
    csum = np.cumsum(g_amt[:-1])
    counts_1_to_m1 = np.arange(1, m, dtype=np.float64)
    means = csum / counts_1_to_m1
    past_count_amt[start + 1 : end] = np.arange(1, m, dtype=np.int64)
    past_avg_amt[start + 1 : end] = means

    # Sample std (ddof=1) requires at least 2 prior values (rows offset >= 2 in group)
    if m >= 3:
        csum_sq = np.cumsum(g_amt[:-2] ** 2)
        c2 = np.arange(1, m - 1, dtype=np.float64)
        means_2 = csum[: m - 2] / c2
        var_sample = np.maximum(0.0, (csum_sq - c2 * (means_2**2)) / np.maximum(1.0, c2 - 1.0))
        past_std_amt[start + 2 : end] = np.sqrt(var_sample)

df["amount_vs_user_avg_ratio"] = np.where(
    np.isnan(past_avg_amt), 1.0, df["amount"] / (past_avg_amt + eps)
)
raw_zscore = (df["amount"] - np.where(np.isnan(past_avg_amt), df["amount"], past_avg_amt)) / (
    past_std_amt + eps
)
df["amount_zscore_user"] = np.where(past_count_amt >= 2, raw_zscore, 0.0)
print(f"Sender features done in {time.perf_counter() - t1:.2f}s")

# --- Chronological & receiver-level past-only features ---
t2 = time.perf_counter()
df = df.sort_values(["step", "_row_id"]).reset_index(drop=True)

df["is_new_receiver"] = (
    df.groupby(["nameOrig", "nameDest"], sort=False).cumcount() == 0
).astype(int)

df["is_new_receiver_for_txn_type"] = (
    df.groupby(["nameOrig", "nameDest", "type"], sort=False).cumcount() == 0
).astype(int)

# Sort by receiver and step for fast receiver windows, then restore chronological order
df = df.sort_values(["nameDest", "step", "_row_id"]).reset_index(drop=True)
recv_cnt_24h, _ = compute_past_window_stats(df, "nameDest", 24, include_amount_sum=False)
recv_in_deg_24h = compute_past_unique_senders(df, "nameDest", "nameOrig", 24)
df["receiver_txn_count_24h"] = recv_cnt_24h
df["receiver_in_degree_24h"] = recv_in_deg_24h

# Restore strict chronological order before context flags and splitting
df = df.sort_values(["step", "_row_id"]).reset_index(drop=True)
print(f"Receiver features done in {time.perf_counter() - t2:.2f}s")

# Context / channel placeholders
df["is_collect_request"] = df["type"].astype(str).str.upper().eq("COLLECT").astype(int)
df["is_new_device"] = 0
df["is_unusual_location"] = 0

# Drop raw IDs, helper column, and step now that derived features are built
df = df.drop(columns=["nameOrig", "step", "nameDest", "_row_id"])

# One-hot encode transaction type (drops raw 'type' automatically)
df = pd.get_dummies(df, columns=["type"], prefix="type", dtype=int)

y = df["isFraud"].astype(int)

dead_cols = [
    "isFraud",
    "is_collect_request",
    "is_new_device",
    "is_unusual_location",
]
X = df.drop(columns=[c for c in dead_cols if c in df.columns]).copy()

n = len(X)
train_end = int(0.70 * n)
val_end = int(0.85 * n)

X_train, y_train = X.iloc[:train_end].copy(), y.iloc[:train_end].copy()
X_val, y_val = X.iloc[train_end:val_end].copy(), y.iloc[train_end:val_end].copy()
X_test, y_test = X.iloc[val_end:].copy(), y.iloc[val_end:].copy()

X_val = X_val.reindex(columns=X_train.columns, fill_value=0)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

from sklearn.preprocessing import StandardScaler

# Clean any +/-inf before scaling
for split_df in (X_train, X_val, X_test):
    split_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    split_df.fillna(0.0, inplace=True)

# Scale continuous numeric features (binary 0/1 flags can stay 0/1 or also be scaled)
binary_cols = [
    c
    for c in X_train.columns
    if c.startswith("type_")
    or c in {
        "is_night_txn",
        "is_weekend",
        "is_merchant_dest",
        "orig_balance_zero",
        "is_round_amount",
        "is_new_receiver",
        "is_new_receiver_for_txn_type",
    }
]
scale_cols = [c for c in X_train.columns if c not in binary_cols]

scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_val_scaled = X_val.copy()
X_test_scaled = X_test.copy()

X_train_scaled[scale_cols] = scaler.fit_transform(X_train[scale_cols])
X_val_scaled[scale_cols] = scaler.transform(X_val[scale_cols])
X_test_scaled[scale_cols] = scaler.transform(X_test[scale_cols])


#_____________________________________________________________________________________________________--

n_pos = int((y_train == 1).sum())
n_neg = int((y_train == 0).sum())
raw_pos_weight = n_neg / max(n_pos, 1)

# Tempered weight is often more stable on small slices than the full ~1137x ratio
tempered_pos_weight = min(raw_pos_weight, 25.0)
print(f"n_pos={n_pos}, n_neg={n_neg}, raw_pos_weight={raw_pos_weight:.1f}, tempered={tempered_pos_weight:.1f}")