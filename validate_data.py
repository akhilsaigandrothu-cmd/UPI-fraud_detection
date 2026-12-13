
import json
import pandas as pd

# Load schema
with open("schemas/dataset_schema.json", "r") as file:
    schema = json.load(file)

file_path = "data/raw/PS_20174392719_1491204439457_log.csv"

required_columns = list(schema["required"])
allowed_types = schema["properties"]["type"]["enum"]

total_rows = 0
invalid_rows = 0

for chunk in pd.read_csv(file_path, chunksize=100_000):

    # Check required columns
    missing_columns = set(required_columns) - set(chunk.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Check values in each chunk
    invalid = (
        chunk["step"].isna()
        | ~chunk["step"].between(1, 743)
        | ~chunk["type"].isin(allowed_types)
        | chunk["amount"].isna()
        | (chunk["amount"] < 0)
        | ~chunk["isFraud"].isin([0, 1])
        | ~chunk["isFlaggedFraud"].isin([0, 1])
    )

    invalid_rows += int(invalid.sum())
    total_rows += len(chunk)

print("Total rows:", total_rows)
print("Invalid rows:", invalid_rows)
print("Valid rows:", total_rows - invalid_rows)
