
import json
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

DATA_DIR = Path("datasets/processed/smart_meter/anomaly")
MODEL_DIR = Path("models/smart_meter")
RESULT_DIR = Path("results/smart_meter/anomaly")

TARGET = "Anomaly_Label"
POSITIVE_CLASS = "Abnormal"
NEGATIVE_CLASS = "Normal"

print("=" * 70)
print("SMART METER - FINAL ANOMALY MODEL EVALUATION")
print("=" * 70)

# Load chronological datasets
train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

# Load threshold selected using validation data
threshold_path = MODEL_DIR / "anomaly_threshold.json"

with open(threshold_path, "r") as file:
    threshold_config = json.load(file)

threshold = float(threshold_config["threshold"])

print("\nSelected threshold:", threshold)

# Combine training and validation data
development_data = pd.concat(
    [train, validation],
    ignore_index=True
)

X_train = development_data.drop(columns=["Timestamp", TARGET])
y_train = development_data[TARGET]

X_test = test.drop(columns=["Timestamp", TARGET])
y_test = test[TARGET]

print("\nDevelopment records:", len(X_train))
print("Test records:", len(X_test))
print("Input features:", X_train.shape[1])

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTest class distribution:")
print(y_test.value_counts())

# Train final Random Forest model
final_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining final Random Forest model...")
final_model.fit(X_train, y_train)

# Predict probabilities on untouched test data
positive_index = list(final_model.classes_).index(POSITIVE_CLASS)

probabilities = final_model.predict_proba(X_test)[:, positive_index]

# Apply validation-selected threshold
predictions = np.where(
    probabilities >= threshold,
    POSITIVE_CLASS,
    NEGATIVE_CLASS
)

# Calculate test metrics
precision = precision_score(
    y_test, predictions,
    pos_label=POSITIVE_CLASS,
    zero_division=0
)

recall = recall_score(
    y_test, predictions,
    pos_label=POSITIVE_CLASS,
    zero_division=0
)

f1 = f1_score(
    y_test, predictions,
    pos_label=POSITIVE_CLASS,
    zero_division=0
)

accuracy = accuracy_score(y_test, predictions)

balanced_acc = balanced_accuracy_score(
    y_test, predictions
)

pr_auc = average_precision_score(
    (y_test == POSITIVE_CLASS).astype(int),
    probabilities
)

roc_auc = roc_auc_score(
    (y_test == POSITIVE_CLASS).astype(int),
    probabilities
)

# Confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=[NEGATIVE_CLASS, POSITIVE_CLASS]
)

print("\n" + "=" * 70)
print("FINAL TEST METRICS")
print("=" * 70)

print(f"Threshold:          {threshold:.2f}")
print(f"Accuracy:           {accuracy:.4f}")
print(f"Precision:          {precision:.4f}")
print(f"Recall:             {recall:.4f}")
print(f"F1-score:           {f1:.4f}")
print(f"Balanced Accuracy:  {balanced_acc:.4f}")
print(f"PR-AUC:             {pr_auc:.4f}")
print(f"ROC-AUC:            {roc_auc:.4f}")

print("\nConfusion Matrix")
print("Rows = Actual | Columns = Predicted")
print("Order: Normal, Abnormal")
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=[NEGATIVE_CLASS, POSITIVE_CLASS],
        zero_division=0
    )
)

# Save final metrics
metrics_df = pd.DataFrame([{
    "Model": "Random Forest",
    "Threshold": threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "Balanced_Accuracy": balanced_acc,
    "PR_AUC": pr_auc,
    "ROC_AUC": roc_auc
}])

metrics_path = RESULT_DIR / "final_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)

# Save predictions
prediction_df = pd.DataFrame({
    "Timestamp": test["Timestamp"],
    "Actual_Label": y_test,
    "Predicted_Label": predictions,
    "Abnormal_Probability": probabilities,
    "Prediction_Correct": (y_test.values == predictions)
})

prediction_path = RESULT_DIR / "test_predictions.csv"
prediction_df.to_csv(prediction_path, index=False)

# Save feature importance
importance_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": final_model.feature_importances_
}).sort_values("Importance", ascending=False)

importance_path = RESULT_DIR / "feature_importance.csv"
importance_df.to_csv(importance_path, index=False)

# Save final model
model_path = MODEL_DIR / "final_anomaly_model.pkl"
joblib.dump(final_model, model_path)

print("\nTop 10 important features:")
print(importance_df.head(10).to_string(index=False))

print("\nSaved files:")
print(model_path)
print(threshold_path)
print(metrics_path)
print(prediction_path)
print(importance_path)

print("\n" + "=" * 70)
print("FINAL ANOMALY EVALUATION COMPLETED")
print("=" * 70)
