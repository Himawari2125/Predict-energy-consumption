
import pandas as pd
from pathlib import Path

FILE = Path("datasets/london_homes.csv")
COVERAGE_FILE = Path("results/london_homes/household_coverage.csv")
OUTPUT = Path("results/london_homes")

print("=" * 70)
print("LONDON HOMES - DAILY GAP ANALYSIS")
print("=" * 70)

# Select households with at least 400 readings
coverage = pd.read_csv(COVERAGE_FILE)

eligible = set(
    coverage.loc[coverage["readings"] >= 400, "LCLid"]
)

print("\nEligible households:", len(eligible))

# Load only eligible households
parts = []

for chunk in pd.read_csv(FILE, chunksize=200_000):
    chunk = chunk[chunk["LCLid"].isin(eligible)].copy()

    if not chunk.empty:
        chunk["Date"] = pd.to_datetime(chunk["Date"])
        parts.append(chunk)

data = pd.concat(parts, ignore_index=True)

data = data.sort_values(["LCLid", "Date"])

# Calculate date gaps within each household
data["Previous_Date"] = (
    data.groupby("LCLid")["Date"].shift(1)
)

data["Gap_Days"] = (
    data["Date"] - data["Previous_Date"]
).dt.days

# Summarize gaps
gap_summary = data.groupby("LCLid").agg(
    readings=("Date", "count"),
    first_date=("Date", "min"),
    last_date=("Date", "max"),
    average_kwh=("KWH", "mean"),
    gaps_over_one_day=(
        "Gap_Days",
        lambda x: (x > 1).sum()
    ),
    largest_gap_days=("Gap_Days", "max")
)

gap_summary["expected_days"] = (
    gap_summary["last_date"] -
    gap_summary["first_date"]
).dt.days + 1

gap_summary["missing_calendar_days"] = (
    gap_summary["expected_days"] -
    gap_summary["readings"]
)

gap_summary["date_completeness_pct"] = (
    gap_summary["readings"] /
    gap_summary["expected_days"] * 100
)

gap_summary.to_csv(
    OUTPUT / "household_daily_gap_analysis.csv"
)

# Overall results
print("\n1. GAP STATISTICS")
print(gap_summary[
    ["gaps_over_one_day", "largest_gap_days",
     "missing_calendar_days", "date_completeness_pct"]
].describe())

print("\n2. HOUSEHOLDS BY DATE COMPLETENESS")

categories = {
    "At least 99% complete": (
        gap_summary["date_completeness_pct"] >= 99
    ).sum(),

    "95% to below 99%": (
        (gap_summary["date_completeness_pct"] >= 95) &
        (gap_summary["date_completeness_pct"] < 99)
    ).sum(),

    "90% to below 95%": (
        (gap_summary["date_completeness_pct"] >= 90) &
        (gap_summary["date_completeness_pct"] < 95)
    ).sum(),

    "Below 90%": (
        gap_summary["date_completeness_pct"] < 90
    ).sum()
}

for category, count in categories.items():
    print(f"{category}: {count}")

print("\n3. HOUSEHOLDS WITH MOST MISSING DAYS")

print(
    gap_summary.nlargest(
        10, "missing_calendar_days"
    )[
        ["readings", "expected_days",
         "missing_calendar_days",
         "date_completeness_pct"]
    ].to_string()
)

print("\n4. HOUSEHOLDS WITH LARGEST DAILY GAPS")

print(
    gap_summary.nlargest(
        10, "largest_gap_days"
    )[
        ["readings", "largest_gap_days",
         "missing_calendar_days",
         "date_completeness_pct"]
    ].to_string()
)

print("\n5. SAVED REPORT")
print(OUTPUT / "household_daily_gap_analysis.csv")

print("\n" + "=" * 70)
print("DAILY GAP ANALYSIS COMPLETED")
print("=" * 70)
