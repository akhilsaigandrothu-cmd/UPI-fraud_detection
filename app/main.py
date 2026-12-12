
import streamlit as st
import pandas as pd
import sys
from pathlib import Path
st.write("Here we will simulate UPI transactions and analyse their risk.")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from src.inference import predict, predict_batch

from feature_engineering import engineer_features, validate_transactions

# Configure the webpage
st.set_page_config(
    page_title="UPI Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Main heading
st.title("UPI Fraud Detection System")

# Introduction
st.write("Welcome! Detect suspicious UPI transactions using Machine Learning.")

st.divider()

# First section
st.header("Transaction Simulator")

st.write("Here we will simulate UPI transactions and analyse their risk.")

# ----------------------------------
# Scenario Preset Function
# ----------------------------------

def set_scenario(amount, hour, sender_before, sender_after,
                 receiver_before, receiver_after, count):

    st.session_state["amount"] = amount
    st.session_state["hour"] = hour
    st.session_state["sender_before"] = sender_before
    st.session_state["sender_after"] = sender_after
    st.session_state["receiver_before"] = receiver_before
    st.session_state["receiver_after"] = receiver_after
    st.session_state["recent_count"] = count


# ----------------------------------
# Transaction Input Form
# ----------------------------------

st.subheader("Enter Transaction Details")

col1, col2 = st.columns(2)

with col1:
    sender_id = st.text_input(
        "Sender ID",
        value="USER001"
    )

    amount = st.number_input(
        "Transaction Amount (₹)",
        min_value=1.0,
        value=500.0,
        key="amount"
    )

    txn_type = st.selectbox(
        "Transaction Type",
        ["P2P", "Merchant Payment", "Bill Payment"]
    )

    sender_bal_before = st.number_input(
        "Sender Balance Before (₹)",
        min_value=0.0,
        value=10000.0,
        key="sender_before"
    )

    sender_bal_after = st.number_input(
        "Sender Balance After (₹)",
        min_value=0.0,
        value=9500.0,
        key="sender_after"
    )

with col2:
    receiver_id = st.text_input(
        "Receiver ID",
        value="USER002"
    )

    device_id = st.text_input(
        "Device ID",
        value="DEVICE001"
    )

    hour = st.slider(
        "Transaction Hour",
        0, 23,
        value=14,
        key="hour"
    )

    receiver_bal_before = st.number_input(
        "Receiver Balance Before (₹)",
        min_value=0.0,
        value=2000.0,
        key="receiver_before"
    )

    receiver_bal_after = st.number_input(
        "Receiver Balance After (₹)",
        min_value=0.0,
        value=2500.0,
        key="receiver_after"
    )


# ----------------------------------
# Quick Scenario Presets
# ----------------------------------

st.divider()

st.subheader("Quick Scenario Presets")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.button(
        "Normal",
        on_click=set_scenario,
        args=(500, 14, 10000, 9500, 2000, 2500, 1),
        use_container_width=True
    )

with c2:
    st.button(
        "High Value",
        on_click=set_scenario,
        args=(90000, 15, 100000, 10000, 5000, 95000, 1),
        use_container_width=True
    )

with c3:
    st.button(
        "Late Night",
        on_click=set_scenario,
        args=(25000, 2, 30000, 5000, 1000, 26000, 1),
        use_container_width=True
    )

with c4:
    st.button(
        "Rapid Burst",
        on_click=set_scenario,
        args=(5000, 23, 50000, 45000, 10000, 15000, 12),
        use_container_width=True
    )


# ----------------------------------
# CSV Dataset Upload
# ----------------------------------

st.divider()
st.subheader("Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload your UPI transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        st.success("CSV uploaded successfully!")

        st.write("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        st.write("Dataset Shape:", df.shape)
        st.write("Total Transactions:", len(df))

        # CSV Column Validation
        required_columns = [
            "amount",
            "hour",
            "sender_before",
            "sender_after",
            "receiver_before",
            "receiver_after"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            st.error(f"Missing required columns: {missing_columns}")

        else:
            st.success("All required columns are present!")

            # Data Validation
            validated_df = validate_transactions(df)

            st.subheader("Data Validation Results")

            valid_count = int(validated_df["is_valid"].sum())
            invalid_count = len(validated_df) - valid_count

            col1, col2 = st.columns(2)

            col1.metric("Valid Transactions", valid_count)
            col2.metric("Flagged Transactions", invalid_count)

            # Separate valid and flagged transactions
            valid_df = validated_df[
                validated_df["is_valid"]
            ].copy()

            flagged_df = validated_df[
                ~validated_df["is_valid"]
            ].copy()

            if invalid_count > 0:
                st.warning("Some transactions have validation issues!")
                st.dataframe(flagged_df, use_container_width=True)
            else:
                st.success("All transactions passed validation!")

            st.subheader("Valid Transactions")
            st.dataframe(valid_df, use_container_width=True)

            # Feature Engineering only on valid transactions
            engineered_df = engineer_features(valid_df)

            st.subheader("Engineered Transaction Features")
            st.dataframe(engineered_df, use_container_width=True)

    except Exception as e:
        st.error(f"Error processing CSV: {e}")

st.subheader("Quick Inference Test")

test_transaction = {
    "step": 10,
    "type": "TRANSFER",
    "amount": 5000.0
}

if st.button("Test Inference"):
    result = predict(test_transaction)


    st.subheader("Inference Result")

    if result["status"] == "model_not_connected":
        st.info(result["message"])
    else:
        st.write(result)
      # ----------------------------------
# PaySim Batch Inference
# ----------------------------------

st.divider()
st.header("PaySim Batch Inference")

if st.button("Run Batch Inference"):

    required = ["step", "type", "amount"]

    paysim_df = pd.read_csv(
        "data/raw/PS_20174392719_1491204439457_log.csv",
        usecols=required,
        nrows=100
    )

    transactions = paysim_df.to_dict(orient="records")
    results = predict_batch(transactions)

    output_df = pd.concat(
        [paysim_df, pd.DataFrame(results)],
        axis=1
    )

    st.success("Batch processing completed!")
    st.dataframe(output_df)

    st.download_button(
        "Download Results",
        output_df.to_csv(index=False),
        file_name="fraud_prediction_results.csv",
        mime="text/csv"
    )