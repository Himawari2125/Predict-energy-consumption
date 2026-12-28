
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

FILE = Path("datasets/london_homes.csv")

COVERAGE_FILE = Path(
    "results/london_homes/household_coverage.csv"
)

OUTPUT = Path("results/london_homes/eda")
OUTPUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 70)
print("LONDON HOMES - EXPLORATORY DATA ANALYSIS")
print("=" * 70)


# ============================================================
# 1. LOAD HOUSEHOLD COVERAGE
# ============================================================

coverage = pd.read_csv(COVERAGE_FILE)

coverage["average_kwh"] = pd.to_numeric(
    coverage["average_kwh"]
)

coverage["readings"] = pd.to_numeric(
    coverage["readings"]
)

print("\nHouseholds available:", len(coverage))


# ============================================================
# 2. PROCESS DATA IN CHUNKS
# ============================================================

daily_parts = []
sample_parts = []

print("\nProcessing original dataset...")

for chunk in pd.read_csv(FILE, chunksize=200_000):

    chunk["Date"] = pd.to_datetime(
        chunk["Date"],
        errors="coerce"
    )

    chunk["KWH"] = pd.to_numeric(
        chunk["KWH"],
        errors="coerce"
    )

    chunk = chunk.dropna(
        subset=["Date", "KWH", "LCLid"]
    )

    # Aggregate consumption by date
    daily = chunk.groupby("Date").agg(
        Total_KWH=("KWH", "sum"),
        Household_Count=("LCLid", "nunique"),
        Reading_Count=("KWH", "count")
    )

    daily_parts.append(daily)

    # Random sample for distribution analysis
    sample_parts.append(
        chunk.sample(
            n=min(15000, len(chunk)),
            random_state=42
        )
    )

print("Chunk processing completed.")


# ============================================================
# 3. COMBINE DAILY AGGREGATIONS
# ============================================================

daily = (
    pd.concat(daily_parts)
    .groupby(level=0)
    .sum()
    .sort_index()
)

daily["Mean_KWH"] = (
    daily["Total_KWH"] / daily["Reading_Count"]
)

sample = pd.concat(
    sample_parts,
    ignore_index=True
)

sample["Date"] = pd.to_datetime(sample["Date"])

# Save aggregate daily data
daily.to_csv(
    OUTPUT / "daily_aggregate.csv"
)


# ============================================================
# 4. DAILY AVERAGE CONSUMPTION
# ============================================================

plt.figure(figsize=(15, 6))

plt.plot(
    daily.index,
    daily["Mean_KWH"],
    linewidth=1
)

plt.title(
    "London Homes: Average Daily Household Consumption"
)

plt.xlabel("Date")
plt.ylabel("Average Daily Consumption (kWh)")

plt.tight_layout()

plt.savefig(
    OUTPUT / "daily_average_consumption.png",
    dpi=300
)

plt.close()


# ============================================================
# 5. DAILY HOUSEHOLD COVERAGE
# ============================================================

plt.figure(figsize=(15, 6))

plt.plot(
    daily.index,
    daily["Household_Count"],
    linewidth=1
)

plt.title(
    "London Homes: Daily Household Record Coverage"
)

plt.xlabel("Date")
plt.ylabel("Number of Households")

plt.tight_layout()

plt.savefig(
    OUTPUT / "daily_household_coverage.png",
    dpi=300
)

plt.close()


# ============================================================
# 6. HOUSEHOLD CONSUMPTION DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=coverage,
    x="average_kwh",
    bins=50,
    kde=True
)

plt.title(
    "Distribution of Average Household Consumption"
)

plt.xlabel("Average Daily Consumption (kWh)")
plt.ylabel("Number of Households")

plt.tight_layout()

plt.savefig(
    OUTPUT / "household_consumption_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 7. TOP 15 HOUSEHOLDS
# ============================================================

top_households = coverage.nlargest(
    15,
    "average_kwh"
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=top_households,
    x="average_kwh",
    y="LCLid"
)

plt.title(
    "Top 15 Households by Average Daily Consumption"
)

plt.xlabel("Average Daily Consumption (kWh)")
plt.ylabel("Household ID")

plt.tight_layout()

plt.savefig(
    OUTPUT / "top_households_consumption.png",
    dpi=300
)

plt.close()


# ============================================================
# 8. DAILY CONSUMPTION DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=sample,
    x="KWH",
    bins=60,
    kde=True
)

plt.title(
    "Daily Electricity Consumption Distribution"
)

plt.xlabel("Daily Consumption (kWh)")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    OUTPUT / "daily_consumption_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# 9. MONTHLY AVERAGE CONSUMPTION
# ============================================================

monthly = (
    daily["Mean_KWH"]
    .resample("ME")
    .mean()
)

plt.figure(figsize=(13, 6))

plt.plot(
    monthly.index,
    monthly.values,
    marker="o"
)

plt.title(
    "Monthly Average Daily Household Consumption"
)

plt.xlabel("Month")
plt.ylabel("Average Daily Consumption (kWh)")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    OUTPUT / "monthly_average_consumption.png",
    dpi=300
)

plt.close()


# ============================================================
# 10. PRINT ANALYSIS RESULTS
# ============================================================

print("\n1. DAILY CONSUMPTION STATISTICS")

print(
    daily["Mean_KWH"].describe()
)

print("\n2. DAILY HOUSEHOLD COVERAGE")

print(
    daily["Household_Count"].describe()
)

print("\n3. HOUSEHOLD AVERAGE CONSUMPTION")

print(
    coverage["average_kwh"].describe()
)

print("\n4. MONTHLY AVERAGE CONSUMPTION")

print(
    monthly.to_string()
)

print("\n5. TOP 10 HOUSEHOLDS")

print(
    top_households.head(10)[
        ["LCLid", "average_kwh", "readings"]
    ].to_string(index=False)
)


# ============================================================
# 11. LIST GENERATED VISUALIZATIONS
# ============================================================

print("\n6. GENERATED PLOTS")

for file in sorted(OUTPUT.glob("*.png")):
    print(file)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("LONDON HOMES EDA COMPLETED")
print("=" * 70)
