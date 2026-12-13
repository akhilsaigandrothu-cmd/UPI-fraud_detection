
import json
from jsonschema import Draft202012Validator

with open("schemas/error_schema.json", "r") as file:
    schema = json.load(file)

valid_error = {
    "error_code": "INVALID_INPUT",
    "message": "Transaction amount must be positive.",
    "details": "Received amount: -500"
}

invalid_error = {
    "error_code": "UNKNOWN_ERROR",
    "message": ""
}

validator = Draft202012Validator(schema)

for name, data in [
    ("Valid error", valid_error),
    ("Invalid error", invalid_error)
]:
    errors = list(validator.iter_errors(data))

    if errors:
        print(f"\n{name}: REJECTED")
        for error in errors:
            print("Error:", error.message)
    else:
        print(f"\n{name}: ACCEPTED")

