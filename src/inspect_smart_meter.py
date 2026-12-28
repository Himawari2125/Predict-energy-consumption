
import pandas as pd
from pathlib import Path

FILE_PATH = Path("datasets/smart_meter.csv")

print("=" * 65)
print("SMART METER DATASET INSPECTION")
print("=" * 65)

df = pd.read_csv(FILE_PATH)

print("\n1. DATASET SHAPE")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n2. COLUMN NAMES")
print(df.columns.tolist())

print("\n3. FIRST 10 RECORDS")
print(df.head(10).to_string())

print("\n4. DATA TYPES")
print(df.dtypes)

print("\n5. MISSING VALUES")
print(df.isnull().sum())

print("\n6. DUPLICATE ROWS")
print(df.duplicated().sum())

print("\n7. NUMERICAL SUMMARY")
print(df.describe().T)

print("\n8. DATASET INFORMATION")
df.info()

print("\n" + "=" * 65)
print("INSPECTION COMPLETED")
print("=" * 65)
