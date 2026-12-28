
import json
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

DATA_DIR = Path("datasets/processed/smart_meter/anomaly")
MODEL_DIR = Path("models/smart_meter")
RESULT_DIR = Path("results/smart_meter/anomaly")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Anomaly_Label"
POSITIVE_CLASS = "Abnormal"

print("=" * 70)
print("SMART METER - ANOMALY THRESHOLD OPTIMIZATION")
print("=" * 70)

train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")

X_train = train.drop(columns=["Timestamp", TARGET])
y_train = train[TARGET]

X_val = validation.drop(columns=["Timestamp", TARGET])
y_val = validation[TARGET]

# Train the selected model using training data only
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest...")
model.fit(X_train, y_train)

# Get abnormal probabilities
positive_index = list(model.classes_).index(POSITIVE_CLASS)
probabilities = model.predict_proba(X_val)[:, positive_index]

actual = (y_val == POSITIVE_CLASS).astype(int)

# Evaluate different thresholds on validation data
thresholds = np.arange(0.05, 0.96, 0.05)

results = []

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        actual, predictions, zero_division=0
    )

    recall = recall_score(
        actual, predictions, zero_division=0
    )

    f1 = f1_score(
        actual, predictions, zero_division=0
    )

    results.append({
        "Threshold": round(float(threshold), 2),
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

results_df = pd.DataFrame(results)

# Select threshold by highest F1.
# If F1 ties, prefer higher recall.
results_df = results_df.sort_values(
    ["F1", "Recall", "Precision"],
    ascending=[False, False, False]
)

best_result = results_df.iloc[0]
best_threshold = float(best_result["Threshold"])

print("\n" + "=" * 70)
print("THRESHOLD COMPARISON")
print("=" * 70)

print(
    results_df.sort_values("Threshold").to_string(index=False)
)

print("\n" + "=" * 70)
print("SELECTED VALIDATION THRESHOLD")
print("=" * 70)

print("Threshold:", best_threshold)
print("Precision:", round(best_result["Precision"], 4))
print("Recall:", round(best_result["Recall"], 4))
print("F1:", round(best_result["F1"], 4))

# Save threshold comparison
comparison_path = RESULT_DIR / "threshold_comparison.csv"
results_df.sort_values("Threshold").to_csv(
    comparison_path,
    index=False
)

# Save selected threshold
threshold_path = MODEL_DIR / "anomaly_threshold.json"

with open(threshold_path, "w") as file:
    json.dump({
        "model": "Random Forest",
        "positive_class": POSITIVE_CLASS,
        "threshold": best_threshold,
        "selection_metric": "Validation F1"
    }, file, indent=4)

print("\nSaved threshold:", threshold_path)
print("Saved comparison:", comparison_path)

print("\n" + "=" * 70)
print("THRESHOLD OPTIMIZATION COMPLETED")
print("=" * 70)
