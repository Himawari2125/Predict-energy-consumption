
import pandas as pd
from pathlib import Path

SOURCE = Path("datasets/london_homes.csv")
GAP_FILE = Path("results/london_homes/household_daily_gap_analysis.csv")

OUTPUT_DIR = Path("datasets/processed/london_homes")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "eligible_households.csv"

MIN_COMPLETENESS = 99.0
CHUNK_SIZE = 200_000

print("=" * 70)
print("LONDON HOMES - HOUSEHOLD DATA PREPARATION")
print("=" * 70)

# 1. Select eligible households
coverage = pd.read_csv(GAP_FILE, index_col="LCLid")

eligible_ids = set(
    coverage.loc[
        coverage["date_completeness_pct"] >= MIN_COMPLETENESS
    ].index
)

print("\nEligible households:", len(eligible_ids))
print("Excluded households:", len(coverage) - len(eligible_ids))

# 2. Remove any previous output
if OUTPUT_FILE.exists():
    OUTPUT_FILE.unlink()

total_rows = 0
zero_readings = 0
first_chunk = True

print("\nFiltering original dataset...")

# 3. Process in chunks to control memory usage
for chunk in pd.read_csv(SOURCE, chunksize=CHUNK_SIZE):

    filtered = chunk[
        chunk["LCLid"].isin(eligible_ids)
    ].copy()

    if filtered.empty:
        continue

    filtered["Date"] = pd.to_datetime(
        filtered["Date"],
        errors="coerce"
    )

    filtered["KWH"] = pd.to_numeric(
        filtered["KWH"],
        errors="coerce"
    )

    filtered = filtered.dropna(
        subset=["LCLid", "Date", "KWH"]
    )

    zero_readings += int((filtered["KWH"] == 0).sum())
    total_rows += len(filtered)

    filtered.to_csv(
        OUTPUT_FILE,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    first_chunk = False

    print("Processed rows:", total_rows)

# 4. Verify output
print("\nChecking saved dataset...")

check = pd.read_csv(
    OUTPUT_FILE,
    nrows=10
)

print("\nSample records:")
print(check.to_string(index=False))

print("\n5. PREPARATION SUMMARY")
print("Eligible households:", len(eligible_ids))
print("Total retained readings:", total_rows)
print("Retained zero readings:", zero_readings)
print("Output file:", OUTPUT_FILE)

print("\n" + "=" * 70)
print("LONDON HOUSEHOLD PREPARATION COMPLETED")
print("=" * 70)
