import pandas as pd
from pathlib import Path

FILE = Path("datasets/london_homes.csv")
OUTPUT = Path("results/london_homes")
OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("LONDON HOMES - HOUSEHOLD COVERAGE ANALYSIS")
print("=" * 70)

household_stats = {}
daily_coverage = {}

for chunk in pd.read_csv(FILE, chunksize=200_000):
    chunk["Date"] = pd.to_datetime(chunk["Date"])

    grouped = chunk.groupby("LCLid").agg(
        readings=("Date", "count"),
        first_date=("Date", "min"),
        last_date=("Date", "max"),
        total_kwh=("KWH", "sum"),
        weighted_sum=("KWH", "sum")
    )

    for household, row in grouped.iterrows():
        if household not in household_stats:
            household_stats[household] = {
                "readings": 0,
                "first_date": row["first_date"],
                "last_date": row["last_date"],
                "total_kwh": 0.0
            }

        stats = household_stats[household]
        stats["readings"] += int(row["readings"])
        stats["first_date"] = min(stats["first_date"], row["first_date"])
        stats["last_date"] = max(stats["last_date"], row["last_date"])
        stats["total_kwh"] += row["total_kwh"]

    daily_counts = chunk.groupby("Date")["LCLid"].nunique()

    for date, count in daily_counts.items():
        daily_coverage[date] = daily_coverage.get(date, 0) + int(count)

coverage = pd.DataFrame.from_dict(household_stats, orient="index")
coverage.index.name = "LCLid"

coverage["average_kwh"] = coverage["total_kwh"] / coverage["readings"]
coverage["coverage_days"] = (
    coverage["last_date"] - coverage["first_date"]
).dt.days + 1

coverage["coverage_percentage"] = (
    coverage["readings"] / coverage["coverage_days"] * 100
)

coverage.to_csv(OUTPUT / "household_coverage.csv")

daily = pd.DataFrame(
    list(daily_coverage.items()),
    columns=["Date", "Households_Recorded"]
).sort_values("Date")

daily.to_csv(OUTPUT / "daily_household_coverage.csv", index=False)

print("\n1. HOUSEHOLD COVERAGE CATEGORIES")

categories = {
    "Very low (<100 readings)": (coverage["readings"] < 100).sum(),
    "Low (100-399 readings)": (
        (coverage["readings"] >= 100) &
        (coverage["readings"] < 400)
    ).sum(),
    "Medium (400-699 readings)": (
        (coverage["readings"] >= 400) &
        (coverage["readings"] < 700)
    ).sum(),
    "High (700+ readings)": (coverage["readings"] >= 700).sum()
}

for category, count in categories.items():
    print(f"{category}: {count}")

print("\n2. HOUSEHOLD COVERAGE STATISTICS")
print(coverage["coverage_percentage"].describe())

print("\n3. DAILY HOUSEHOLD COVERAGE")
print(daily["Households_Recorded"].describe())

print("\n4. DAYS WITH LOWEST HOUSEHOLD COVERAGE")
print(daily.nsmallest(10, "Households_Recorded").to_string(index=False))

print("\n5. HOUSEHOLDS WITH HIGHEST COVERAGE")
print(coverage.nlargest(10, "readings")[
    ["readings", "first_date", "last_date", "average_kwh"]
].to_string())

print("\n6. HOUSEHOLDS WITH LOWEST COVERAGE")
print(coverage.nsmallest(10, "readings")[
    ["readings", "first_date", "last_date", "average_kwh"]
].to_string())

print("\n7. OUTPUT FILES")
print(OUTPUT / "household_coverage.csv")
print(OUTPUT / "daily_household_coverage.csv")

print("\n" + "=" * 70)
print("HOUSEHOLD COVERAGE ANALYSIS COMPLETED")
print("=" * 70)
