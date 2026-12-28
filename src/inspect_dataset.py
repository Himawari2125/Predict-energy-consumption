
import pandas as pd
from pathlib import Path

DATA_PATH = Path("datasets/household_power_consumption.txt")

print("=" * 65)
print("FULL HOUSEHOLD POWER CONSUMPTION DATASET ANALYSIS")
print("=" * 65)

total_rows = 0
missing_values = None
numeric_sum = None
numeric_count = None
numeric_min = None
numeric_max = None
first_date = None
last_date = None

# Read dataset in chunks to control memory usage
for chunk in pd.read_csv(
    DATA_PATH,
    sep=";",
    na_values=["?"],
    chunksize=200_000
):
    total_rows += len(chunk)

    if missing_values is None:
        missing_values = chunk.isnull().sum()
    else:
        missing_values += chunk.isnull().sum()

    numeric = chunk.select_dtypes(include="number")

    if numeric_sum is None:
        numeric_sum = numeric.sum()
        numeric_count = numeric.count()
        numeric_min = numeric.min()
        numeric_max = numeric.max()
    else:
        numeric_sum += numeric.sum()
        numeric_count += numeric.count()
        numeric_min = pd.concat([numeric_min, numeric.min()], axis=1).min(axis=1)
        numeric_max = pd.concat([numeric_max, numeric.max()], axis=1).max(axis=1)

    dates = pd.to_datetime(
        chunk["Date"],
        format="%d/%m/%Y",
        errors="coerce"
    )

    chunk_min = dates.min()
    chunk_max = dates.max()

    first_date = chunk_min if first_date is None else min(first_date, chunk_min)
    last_date = chunk_max if last_date is None else max(last_date, chunk_max)

print("\n1. TOTAL ROWS:", total_rows)
print("2. TOTAL COLUMNS: 9")

print("\n3. DATE RANGE")
print("Start:", first_date)
print("End:", last_date)

print("\n4. MISSING VALUES")
print(missing_values)

print("\n5. MISSING VALUE PERCENTAGE")
print((missing_values / total_rows * 100).round(2))

print("\n6. NUMERICAL COLUMN AVERAGES")
print((numeric_sum / numeric_count).round(3))

print("\n7. NUMERICAL COLUMN MINIMUM")
print(numeric_min)

print("\n8. NUMERICAL COLUMN MAXIMUM")
print(numeric_max)

print("\n9. TOTAL MISSING VALUES:", missing_values.sum())

print("\n" + "=" * 65)
print("FULL DATASET ANALYSIS COMPLETED")
print("=" * 65)
