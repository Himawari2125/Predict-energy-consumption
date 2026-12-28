
import pandas as pd
import numpy as np
from pathlib import Path

SOURCE = Path(
    "datasets/processed/london_homes/eligible_households.csv"
)

OUTPUT_DIR = Path(
    "datasets/processed/london_homes/forecasting"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("LONDON HOMES - FORECASTING FEATURE ENGINEERING")
print("=" * 70)

# 1. Load and sort data
print("\n1. Loading household data...")

df = pd.read_csv(SOURCE, parse_dates=["Date"])

df = df.sort_values(
    ["LCLid", "Date"]
).reset_index(drop=True)

print("Rows loaded:", len(df))
print("Households:", df["LCLid"].nunique())

grouped = df.groupby("LCLid", sort=False)

# 2. Create next-day target
print("\n2. Creating next-calendar-day target...")

df["Next_Date"] = grouped["Date"].shift(-1)
df["Target"] = grouped["KWH"].shift(-1)

valid_next_day = (
    df["Next_Date"] == df["Date"] + pd.Timedelta(days=1)
)

df["Target_Date"] = df["Date"] + pd.Timedelta(days=1)

df.loc[~valid_next_day, "Target"] = np.nan

# 3. Calendar-based lag features
print("\n3. Creating calendar lag features...")

for lag in [1, 7, 14, 30]:

    lag_kwh = grouped["KWH"].shift(lag)
    lag_date = grouped["Date"].shift(lag)

    correct_date = (
        lag_date == df["Date"] - pd.Timedelta(days=lag)
    )

    df[f"lag_{lag}"] = lag_kwh.where(correct_date)

# 4. Rolling features
print("\n4. Creating rolling features...")

for window in [7, 14, 30]:

    df[f"rolling_mean_{window}_readings"] = (
        df.groupby("LCLid", sort=False)["KWH"]
        .transform(
            lambda series: series.rolling(
                window=window,
                min_periods=window
            ).mean()
        )
    )

# 5. Calendar features for the target date
print("\n5. Creating calendar features...")

target_date = df["Target_Date"]

df["target_day_of_week"] = target_date.dt.dayofweek
df["target_month"] = target_date.dt.month
df["target_day"] = target_date.dt.day
df["target_is_weekend"] = (
    target_date.dt.dayofweek >= 5
).astype(int)

df["target_day_sin"] = np.sin(
    2 * np.pi * target_date.dt.dayofweek / 7
)

df["target_day_cos"] = np.cos(
    2 * np.pi * target_date.dt.dayofweek / 7
)

df["target_month_sin"] = np.sin(
    2 * np.pi * target_date.dt.month / 12
)

df["target_month_cos"] = np.cos(
    2 * np.pi * target_date.dt.month / 12
)

# 6. Retain valid next-day targets
print("\n6. Removing rows without a next-day target...")

df = df.dropna(subset=["Target"]).copy()

print("Valid next-day forecasting records:", len(df))

# 7. Select model features
feature_columns = [
    "KWH",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "rolling_mean_7_readings",
    "rolling_mean_14_readings",
    "rolling_mean_30_readings",
    "target_day_of_week",
    "target_month",
    "target_day",
    "target_is_weekend",
    "target_day_sin",
    "target_day_cos",
    "target_month_sin",
    "target_month_cos"
]

# Keep household ID for tracking, not as a model feature
final_df = df[
    ["LCLid", "Date", "Target_Date", "Target"]
    + feature_columns
].copy()

# 8. Chronological split by target date
print("\n7. Creating chronological splits...")

unique_dates = np.sort(
    final_df["Target_Date"].unique()
)

train_end = unique_dates[
    int(len(unique_dates) * 0.70) - 1
]

validation_end = unique_dates[
    int(len(unique_dates) * 0.85) - 1
]

train = final_df[
    final_df["Target_Date"] <= train_end
]

validation = final_df[
    (final_df["Target_Date"] > train_end)
    & (final_df["Target_Date"] <= validation_end)
]

test = final_df[
    final_df["Target_Date"] > validation_end
]

# 9. Save datasets
print("\n8. Saving datasets...")

train.to_csv(OUTPUT_DIR / "train.csv", index=False)
validation.to_csv(
    OUTPUT_DIR / "validation.csv", index=False
)
test.to_csv(OUTPUT_DIR / "test.csv", index=False)

# 10. Summary
print("\n" + "=" * 70)
print("FORECASTING DATASET SUMMARY")
print("=" * 70)

print("\nTotal records:", len(final_df))
print("Feature count:", len(feature_columns))

print("\nTrain:", len(train))
print("Train dates:",
      train["Target_Date"].min(),
      "to",
      train["Target_Date"].max())

print("\nValidation:", len(validation))
print("Validation dates:",
      validation["Target_Date"].min(),
      "to",
      validation["Target_Date"].max())

print("\nTest:", len(test))
print("Test dates:",
      test["Target_Date"].min(),
      "to",
      test["Target_Date"].max())

print("\nMissing feature values:")
print(final_df[feature_columns].isna().sum())

print("\nTarget statistics:")
print(final_df["Target"].describe())

print("\nSaved files:")
print(OUTPUT_DIR / "train.csv")
print(OUTPUT_DIR / "validation.csv")
print(OUTPUT_DIR / "test.csv")

print("\n" + "=" * 70)
print("LONDON FORECASTING PREPARATION COMPLETED")
print("=" * 70)
