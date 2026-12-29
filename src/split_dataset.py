
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "datasets" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = {
    "1min": 1,
    "1hour": 60,
    "24hours": 1440
}

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

print("=" * 65)
print("CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLITTING")
print("=" * 65)

summary = []

for name, horizon in HORIZONS.items():

    print("\n" + "-" * 65)
    print(f"PROCESSING: {name.upper()}")

    file_path = DATA_DIR / f"household_features_{name}.csv"

    df = pd.read_csv(
        file_path,
        parse_dates=["Datetime"]
    )

    df = df.sort_values("Datetime").reset_index(drop=True)

    start_time = df["Datetime"].min()
    end_time = df["Datetime"].max()

    total_duration = end_time - start_time

    train_boundary = (
        start_time + total_duration * TRAIN_RATIO
    )

    validation_boundary = (
        start_time + total_duration
        * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    embargo = pd.Timedelta(minutes=horizon)

    # Training targets must remain before validation.
    train_mask = (
        df["Datetime"] < train_boundary - embargo
    )

    # Validation targets must remain before testing.
    validation_mask = (
        (df["Datetime"] >= train_boundary)
        & (
            df["Datetime"]
            < validation_boundary - embargo
        )
    )

    # Testing uses the final chronological period.
    test_mask = (
        df["Datetime"] >= validation_boundary
    )

    splits = {
        "Train": df.loc[train_mask],
        "Validation": df.loc[validation_mask],
        "Test": df.loc[test_mask]
    }

    print("DATASET START:", start_time)
    print("DATASET END:", end_time)
    print("TRAIN BOUNDARY:", train_boundary)
    print("VALIDATION BOUNDARY:", validation_boundary)
    print("EMBARGO:", horizon, "minutes")

    for split_name, split_df in splits.items():

        print(
            f"{split_name}: "
            f"{len(split_df):,} records"
        )

        print(
            f"  Date range: "
            f"{split_df['Datetime'].min()} "
            f"to {split_df['Datetime'].max()}"
        )

        summary.append({
            "horizon": name,
            "split": split_name,
            "records": len(split_df),
            "start": split_df["Datetime"].min(),
            "end": split_df["Datetime"].max()
        })

    # Check chronological separation
    assert (
        splits["Train"]["Datetime"].max()
        < splits["Validation"]["Datetime"].min()
    )

    assert (
        splits["Validation"]["Datetime"].max()
        < splits["Test"]["Datetime"].min()
    )

    # Check that all records have valid targets
    assert df["target"].notna().all()

    print("Chronological checks: PASSED")

# Save summary
summary_df = pd.DataFrame(summary)

summary_path = RESULTS_DIR / "split_summary.csv"
summary_df.to_csv(summary_path, index=False)

print("\n" + "=" * 65)
print("SPLITTING SUMMARY")
print("=" * 65)

print(summary_df.to_string(index=False))

print("\nSUMMARY SAVED:")
print(summary_path)

print("\nCHRONOLOGICAL SPLITTING COMPLETED")
