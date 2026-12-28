
import pandas as pd
from pathlib import Path

FILE = Path("datasets/london_homes.csv")

print("=" * 70)
print("LONDON HOMES ENERGY DATA - DATASET INSPECTION")
print("=" * 70)

total_rows = 0
households = set()
missing_values = {}
duplicate_rows = 0
negative_values = 0
zero_values = 0
min_date = None
max_date = None
kwh_min = float("inf")
kwh_max = float("-inf")
kwh_sum = 0
kwh_count = 0

household_stats = {}

for chunk in pd.read_csv(FILE, chunksize=200_000):

    total_rows += len(chunk)

    chunk["Date"] = pd.to_datetime(chunk["Date"], errors="coerce")

    households.update(chunk["LCLid"].dropna().unique())

    duplicate_rows += chunk.duplicated().sum()

    missing = chunk.isna().sum()
    for col, count in missing.items():
        missing_values[col] = missing_values.get(col, 0) + count

    negative_values += (chunk["KWH"] < 0).sum()
    zero_values += (chunk["KWH"] == 0).sum()

    if chunk["Date"].notna().any():
        chunk_min = chunk["Date"].min()
        chunk_max = chunk["Date"].max()

        min_date = chunk_min if min_date is None else min(min_date, chunk_min)
        max_date = chunk_max if max_date is None else max(max_date, chunk_max)

    kwh_min = min(kwh_min, chunk["KWH"].min())
    kwh_max = max(kwh_max, chunk["KWH"].max())

    kwh_sum += chunk["KWH"].sum()
    kwh_count += chunk["KWH"].count()

    stats = chunk.groupby("LCLid")["KWH"].agg(
        ["count", "sum", "mean", "min", "max"]
    )

    for household, row in stats.iterrows():
        if household not in household_stats:
            household_stats[household] = [
                int(row["count"]),
                row["sum"],
                row["mean"] * row["count"],
                row["min"],
                row["max"]
            ]
        else:
            old = household_stats[household]
            old[0] += int(row["count"])
            old[1] += row["sum"]
            old[2] += row["mean"] * row["count"]
            old[3] = min(old[3], row["min"])
            old[4] = max(old[4], row["max"])

print("\n1. DATASET SIZE")
print("Total rows:", total_rows)
print("Unique households:", len(households))

print("\n2. DATE RANGE")
print("Start date:", min_date)
print("End date:", max_date)

print("\n3. MISSING VALUES")
for col, count in missing_values.items():
    print(f"{col}: {count}")

print("\n4. DUPLICATES AND INVALID VALUES")
print("Duplicate rows:", duplicate_rows)
print("Negative KWH readings:", negative_values)
print("Zero KWH readings:", zero_values)

print("\n5. KWH STATISTICS")
print("Minimum:", kwh_min)
print("Maximum:", kwh_max)
print("Mean:", kwh_sum / kwh_count if kwh_count else None)

print("\n6. HOUSEHOLD COVERAGE")
coverage = pd.DataFrame.from_dict(
    household_stats,
    orient="index",
    columns=["readings", "total", "sum_for_mean", "min", "max"]
)

coverage["mean"] = coverage["sum_for_mean"] / coverage["readings"]

print(coverage["readings"].describe())

print("\n7. HOUSEHOLD SAMPLE")
print(coverage.head(10).to_string())

print("\n8. HOUSEHOLDS WITH FEWEST READINGS")
print(coverage.nsmallest(10, "readings")["readings"])

print("\n9. HOUSEHOLDS WITH MOST READINGS")
print(coverage.nlargest(10, "readings")["readings"])

print("\n" + "=" * 70)
print("DATASET INSPECTION COMPLETED")
print("=" * 70)
