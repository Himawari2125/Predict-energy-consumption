
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "household_power_consumption.txt"
)

print("=" * 60)
print("HOUSEHOLD POWER CONSUMPTION - DATASET INSPECTION")
print("=" * 60)

# Read dataset
df = pd.read_csv(
    DATA_PATH,
    sep=";",
    low_memory=False,
    na_values=["?"]
)

# Basic information
print("\n1. DATASET SHAPE")
print(df.shape)

print("\n2. COLUMN NAMES")
print(df.columns.tolist())

print("\n3. FIRST FIVE ROWS")
print(df.head())

print("\n4. DATA TYPES")
print(df.dtypes)

print("\n5. MISSING VALUES")
print(df.isnull().sum())

print("\n6. DUPLICATE ROWS")
print(df.duplicated().sum())

print("\n7. DATASET INFORMATION")
df.info()

# Combine date and time for date-range inspection
timestamps = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S",
    errors="coerce"
)

print("\n8. DATE RANGE")
print("Start:", timestamps.min())
print("End:", timestamps.max())

print("\n9. NUMERIC SUMMARY")
print(df.describe())

print("\n" + "=" * 60)
print("INSPECTION COMPLETED")
print("=" * 60)

