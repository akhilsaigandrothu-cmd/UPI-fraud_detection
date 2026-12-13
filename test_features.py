
import pandas as pd
from feature_engineering import engineer_features

df = pd.read_csv("sample_transactions.csv")

result = engineer_features(df)

print(result.head())
print("\nNew columns:")
print(result.columns.tolist())

