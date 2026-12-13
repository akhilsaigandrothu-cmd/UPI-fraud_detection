
VALID_TRANSACTION_TYPES = {
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
}


def validate_input(transaction):
    """Validate the basic PaySim transaction input."""

    if not isinstance(transaction, dict):
        raise ValueError("Transaction must be a dictionary.")

    required_fields = {"step", "type", "amount"}

    missing = required_fields - transaction.keys()

    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")

    step = transaction["step"]
    txn_type = transaction["type"]
    amount = transaction["amount"]

    if isinstance(step, bool) or not isinstance(step, int):
        raise ValueError("step must be an integer.")

    if not 1 <= step <= 743:
        raise ValueError("step must be between 1 and 743.")

    if txn_type not in VALID_TRANSACTION_TYPES:
        raise ValueError("Invalid transaction type.")

    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise ValueError("amount must be numeric.")

    if amount <= 0:
        raise ValueError("amount must be greater than zero.")


def predict(transaction):
    """
    Temporary mock inference function.
    Replace the placeholder when the trained model is integrated.
    """

    validate_input(transaction)

    return {
        "prediction": None,
        "fraud_probability": None,
        "status": "model_not_connected",
        "message": "Input validated. ML model integration is pending."
    }
def predict_batch(transactions):
    """Run inference on multiple transactions."""

    if not isinstance(transactions, list):
        raise ValueError("transactions must be a list.")

    results = []

    for transaction in transactions:
        try:
            result = predict(transaction)
            results.append(result)
        except ValueError as e:
            results.append({
                "prediction": None,
                "fraud_probability": None,
                "status": "invalid_input",
                "message": str(e)
            })

    return results