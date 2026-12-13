

import json
from jsonschema import Draft202012Validator

with open("schemas/input_schema.json", "r") as file:
    schema = json.load(file)

valid_input = {
    "step": 100,
    "type": "TRANSFER",
    "amount": 5000.0
}

invalid_input = {
    "step": 100,
    "type": "UNKNOWN",
    "amount": -500
}

validator = Draft202012Validator(schema)

for name, data in [
    ("Valid input", valid_input),
    ("Invalid input", invalid_input)
]:
    errors = list(validator.iter_errors(data))

    if errors:
        print(f"\n{name}: REJECTED")
        for error in errors:
            print("Error:", error.message)
    else:
        print(f"\n{name}: ACCEPTED")
