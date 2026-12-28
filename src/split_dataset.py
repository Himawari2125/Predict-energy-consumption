
import pandas as pd
from pathlib import Path

INPUT_PATH = Path("datasets/processed/household_power_features.csv")
OUTPUT_DIR = Path("datasets/processed/splits")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("CHRONOLOGICAL DATASET SPLITTING")
print("=" * 65)

# Load feature dataset
df = pd.read_csv(
    INPUT_PATH,
    parse_dates=["datetime", "target_datetime"],
    index_col="datetime"
)

print("\n1. TOTAL RECORDS:", len(df))

# Define chronological split boundaries
total_records = len(df)

train_end = int(total_records * 0.70)
validation_end = int(total_records * 0.85)

# Split without shuffling
train_df = df.iloc[:train_end].copy()

validation_df = df.iloc[
    train_end:validation_end
].copy()

test_df = df.iloc[validation_end:].copy()

# Save splits
train_df.to_csv(OUTPUT_DIR / "train.csv")
validation_df.to_csv(OUTPUT_DIR / "validation.csv")
test_df.to_csv(OUTPUT_DIR / "test.csv")

# Display split information
print("\n2. SPLIT SUMMARY")

splits = {
    "Training": train_df,
    "Validation": validation_df,
    "Testing": test_df
}

for name, data in splits.items():
    print(f"\n{name}:")
    print("Records:", len(data))
    print("Start:", data.index.min())
    print("End:", data.index.max())
    print("Target end:", data["target_datetime"].max())

# Check chronological ordering
print("\n3. CHRONOLOGICAL ORDER CHECK")

print(
    "Train before validation:",
    train_df.index.max() < validation_df.index.min()
)

print(
    "Validation before test:",
    validation_df.index.max() < test_df.index.min()
)

# Check for missing values
print("\n4. MISSING VALUE CHECK")

for name, data in splits.items():
    print(name, ":", data.isnull().sum().sum())

print("\n5. SAVED FILES")
print(OUTPUT_DIR / "train.csv")
print(OUTPUT_DIR / "validation.csv")
print(OUTPUT_DIR / "test.csv")

print("\n" + "=" * 65)
print("DATASET SPLITTING COMPLETED")
print("=" * 65)
