
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import confusion_matrix

FORECAST_DIR = Path("results/smart_meter/forecasting")
ANOMALY_DIR = Path("results/smart_meter/anomaly")

PLOT_DIR = Path("results/smart_meter/plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 70)
print("SMART METER - GENERATING FINAL DIAGNOSTIC PLOTS")
print("=" * 70)

# --------------------------------------------------
# 1. Forecasting: Actual vs Predicted
# --------------------------------------------------

forecast = pd.read_csv(
    FORECAST_DIR / "test_predictions.csv"
)

plt.figure(figsize=(14, 6))
plt.plot(
    forecast["Timestamp"],
    forecast["Actual_Consumption"],
    label="Actual",
    linewidth=1
)
plt.plot(
    forecast["Timestamp"],
    forecast["Predicted_Consumption"],
    label="Extra Trees Prediction",
    linewidth=1
)

plt.title("Smart Meter: Actual vs Predicted Consumption")
plt.xlabel("Timestamp")
plt.ylabel("Normalized Electricity Consumption")
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(
    PLOT_DIR / "forecast_actual_vs_predicted.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 2. Forecasting: Prediction error distribution
# --------------------------------------------------

plt.figure(figsize=(10, 6))
sns.histplot(
    forecast["Prediction_Error"],
    bins=40,
    kde=True
)
plt.axvline(0, linestyle="--")
plt.title("Smart Meter: Forecast Prediction Error Distribution")
plt.xlabel("Actual - Predicted")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(
    PLOT_DIR / "forecast_error_distribution.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 3. Forecasting: Feature importance
# --------------------------------------------------

forecast_importance = pd.read_csv(
    FORECAST_DIR / "feature_importance.csv"
).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(
    data=forecast_importance,
    x="Importance",
    y="Feature"
)
plt.title("Smart Meter: Top Forecasting Features")
plt.tight_layout()
plt.savefig(
    PLOT_DIR / "forecast_feature_importance.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 4. Anomaly: Confusion matrix
# --------------------------------------------------

anomaly = pd.read_csv(
    ANOMALY_DIR / "test_predictions.csv"
)

cm = confusion_matrix(
    anomaly["Actual_Label"],
    anomaly["Predicted_Label"],
    labels=["Normal", "Abnormal"]
)

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Abnormal"],
    yticklabels=["Normal", "Abnormal"]
)
plt.title("Smart Meter: Anomaly Classification Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig(
    PLOT_DIR / "anomaly_confusion_matrix.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 5. Anomaly: Feature importance
# --------------------------------------------------

anomaly_importance = pd.read_csv(
    ANOMALY_DIR / "feature_importance.csv"
).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(
    data=anomaly_importance,
    x="Importance",
    y="Feature"
)
plt.title("Smart Meter: Top Anomaly Classification Features")
plt.tight_layout()
plt.savefig(
    PLOT_DIR / "anomaly_feature_importance.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 6. Anomaly: Probability distribution
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    data=anomaly,
    x="Abnormal_Probability",
    hue="Actual_Label",
    bins=30,
    stat="density",
    common_norm=False,
    element="step",
    fill=False
)

plt.axvline(
    0.35,
    linestyle="--",
    label="Selected threshold (0.35)"
)

plt.title("Smart Meter: Abnormal Probability Distribution")
plt.xlabel("Predicted Probability of Abnormal")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.savefig(
    PLOT_DIR / "anomaly_probability_distribution.png",
    dpi=300
)
plt.close()

print("\nGenerated plots:")

for file in sorted(PLOT_DIR.glob("*.png")):
    print(file)

print("\n" + "=" * 70)
print("SMART METER DIAGNOSTIC PLOTS COMPLETED")
print("=" * 70)
