
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

DATA_DIR = Path("datasets/processed/smart_meter/anomaly")
MODEL_DIR = Path("models/smart_meter")
RESULT_DIR = Path("results/smart_meter/anomaly")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Anomaly_Label"
POSITIVE_CLASS = "Abnormal"

print("=" * 70)
print("SMART METER - ANOMALY CLASSIFICATION TRAINING")
print("=" * 70)

train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")

DROP_COLUMNS = ["Timestamp", TARGET]

X_train = train.drop(columns=DROP_COLUMNS)
y_train = train[TARGET]

X_val = validation.drop(columns=DROP_COLUMNS)
y_val = validation[TARGET]

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Features:", X_train.shape[1])

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nValidation class distribution:")
print(y_val.value_counts())

if y_train.nunique() < 2 or y_val.nunique() < 2:
    raise ValueError(
        "Training and validation must both contain Normal and Abnormal records."
    )

# Candidate classification models
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        )
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}
validation_predictions = {}

for name, model in models.items():
    print(f"\nTraining: {name}")

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)
    positive_index = list(model.classes_).index(POSITIVE_CLASS)

    positive_probabilities = probabilities[:, positive_index]

    predictions = np.where(
        positive_probabilities >= 0.5,
        POSITIVE_CLASS,
        "Normal"
    )

    precision = precision_score(
        y_val, predictions,
        pos_label=POSITIVE_CLASS,
        zero_division=0
    )

    recall = recall_score(
        y_val, predictions,
        pos_label=POSITIVE_CLASS,
        zero_division=0
    )

    f1 = f1_score(
        y_val, predictions,
        pos_label=POSITIVE_CLASS,
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_val, predictions
    )

    pr_auc = average_precision_score(
        (y_val == POSITIVE_CLASS).astype(int),
        positive_probabilities
    )

    roc_auc = roc_auc_score(
        (y_val == POSITIVE_CLASS).astype(int),
        positive_probabilities
    )

    results.append({
        "Model": name,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Balanced_Accuracy": balanced_acc,
        "PR_AUC": pr_auc,
        "ROC_AUC": roc_auc
    })

    trained_models[name] = model
    validation_predictions[name] = {
        "predictions": predictions,
        "probabilities": positive_probabilities
    }

# Compare models primarily by PR-AUC
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="PR_AUC",
    ascending=False
)

results_path = RESULT_DIR / "model_comparison_validation.csv"
results_df.to_csv(results_path, index=False)

print("\n" + "=" * 70)
print("VALIDATION MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

# Select best model using validation PR-AUC
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

best_predictions = validation_predictions[best_name]["predictions"]

print("\nBest model:", best_name)

print("\nConfusion Matrix (Actual rows, Predicted columns)")
print("Order: Normal, Abnormal")

print(
    confusion_matrix(
        y_val,
        best_predictions,
        labels=["Normal", "Abnormal"]
    )
)

model_path = MODEL_DIR / "best_anomaly_model.pkl"
joblib.dump(best_model, model_path)

print("\nSaved model:", model_path)
print("Saved comparison:", results_path)

print("\n" + "=" * 70)
print("ANOMALY CLASSIFICATION TRAINING COMPLETED")
print("=" * 70)
