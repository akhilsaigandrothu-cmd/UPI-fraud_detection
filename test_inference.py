
import pytest
from src.inference import predict


def test_valid_transaction():
    result = predict({
        "step": 10,
        "type": "TRANSFER",
        "amount": 5000.0
    })

    assert result["status"] == "model_not_connected"
    assert result["prediction"] is None


def test_missing_amount():
    with pytest.raises(ValueError, match="Missing fields"):
        predict({"step": 10, "type": "TRANSFER"})


def test_invalid_transaction_type():
    with pytest.raises(ValueError, match="Invalid transaction type"):
        predict({
            "step": 10,
            "type": "UPI",
            "amount": 5000
        })


def test_negative_amount():
    with pytest.raises(ValueError, match="greater than zero"):
        predict({
            "step": 10,
            "type": "TRANSFER",
            "amount": -500
        })

from src.inference import predict_batch


def test_batch_with_valid_and_invalid_transactions():
    transactions = [
        {"step": 10, "type": "TRANSFER", "amount": 5000},
        {"step": 20, "type": "UPI", "amount": 1000},
        {"step": 30, "type": "PAYMENT", "amount": 200}
    ]

    results = predict_batch(transactions)

    assert len(results) == 3
    assert results[0]["status"] == "model_not_connected"
    assert results[1]["status"] == "invalid_input"
    assert results[2]["status"] == "model_not_connected"


def test_batch_rejects_non_list():
    with pytest.raises(ValueError, match="must be a list"):
        predict_batch({"step": 10})
