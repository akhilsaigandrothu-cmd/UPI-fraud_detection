
import json
from jsonschema import Draft202012Validator

with open("schemas/output_schema.json", "r") as file:
    schema = json.load(file)

valid_output = {
    "transaction_id": "TXN001",
    "fraud_probability": 0.92,
    "prediction": "FRAUD"
}

invalid_output = {
    "transaction_id": "TXN002",
    "fraud_probability": 1.5,
    "prediction": "SUSPICIOUS"
}

validator = Draft202012Validator(schema)

for name, data in [
    ("Valid output", valid_output),
    ("Invalid output", invalid_output)
]:
    errors = list(validator.iter_errors(data))

    if errors:
        print(f"\n{name}: REJECTED")
        for error in errors:
            print("Error:", error.message)
    else:
        print(f"\n{name}: ACCEPTED")
