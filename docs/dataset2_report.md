# Dataset 2: Smart Meter Electricity Consumption — Analysis and Modeling Report

## 1. Introduction

This report documents the preprocessing, exploratory data analysis, feature engineering, forecasting, and anomaly classification performed using the Smart Meter Electricity Consumption dataset.

The dataset contains electricity consumption readings along with environmental variables and anomaly labels. Two machine learning tasks were developed:

1. **Electricity Consumption Forecasting:** Predict the next 30-minute electricity consumption reading.
2. **Anomaly Classification:** Predict whether a reading is labeled Normal or Abnormal.

Both tasks use chronological data splitting to preserve the time order and reduce the risk of information leakage.

## 2. Dataset Description

**Dataset:** Smart Meter Electricity Consumption
**Source:** Kaggle — Smart Meter Electricity Consumption Dataset
**Original file:** `datasets/smart_meter.csv`

The dataset contains 5,000 records and seven columns.

| Column | Description |
|---|---|
| Timestamp | Date and time of the reading |
| Electricity_Consumed | Electricity consumption reading |
| Temperature | Temperature feature |
| Humidity | Humidity feature |
| Wind_Speed | Wind speed feature |
| Avg_Past_Consumption | Historical consumption-related feature |
| Anomaly_Label | Normal or Abnormal label |

The readings cover 1 January 2024 to 14 April 2024, at regular 30-minute intervals.

**Important:** Numeric measurements are normalized approximately between 0 and 1. Their original physical units were not confirmed, so the report does not interpret them as kWh, degrees Celsius, or other physical units.

## 3. Data Quality Assessment

The following checks were performed:

- Total records: 5,000
- Total columns: 7
- Missing values: 0
- Duplicate records: 0
- Duplicate timestamps: 0
- Chronological ordering: Verified
- Sampling interval: 30 minutes
- Missing time intervals: None

### Anomaly distribution

| Class | Records | Percentage |
|---|---:|---:|
| Normal | 4,750 | 95% |
| Abnormal | 250 | 5% |
| Total | 5,000 | 100% |

The dataset is imbalanced because abnormal observations represent only 5% of the records. This imbalance was considered during classification evaluation.

## 4. Exploratory Data Analysis

EDA was conducted to understand consumption patterns, anomaly behavior, feature relationships, and temporal variation.

The following visualizations were generated:

- Consumption over time
- Normal versus abnormal consumption distribution
- Hourly consumption patterns
- Correlation heatmap
- Anomaly class distribution

### Key observations

1. Electricity consumption varies over time.
2. Abnormal records exhibit a wider consumption distribution than normal records.
3. Hourly average consumption shows relatively modest variation.
4. Weather variables have weak simple linear correlations with electricity consumption.
5. Monthly anomaly prevalence varies:
   - January: 4.17%
   - February: 4.38%
   - March: 6.59%
   - April: 4.59%

The `Avg_Past_Consumption` feature showed a strong relationship with historical rolling consumption averages. Since its exact calculation and availability at prediction time were not established, it was excluded from both modeling tasks to reduce potential leakage.

### EDA output directory

`results/smart_meter/eda/`

## 5. Feature Engineering and Data Preparation

Two separate datasets were prepared because forecasting and anomaly classification have different prediction objectives.

### 5.1 Forecasting features

The forecasting task predicts electricity consumption for the next 30-minute interval.

Engineered features include:

- Current electricity consumption
- Lagged consumption values
- Rolling consumption averages
- Temperature, humidity, and wind speed
- Hour, day, month, and weekday features
- Cyclical time features

Lag intervals used: 1, 2, 4, 8, and 48 readings.

Rolling windows used: 4, 8, and 48 readings.

The target is the next 30-minute consumption value.

After feature engineering, 4,951 records remained.

### 5.2 Anomaly classification features

The classification task predicts the existing `Anomaly_Label`.

Input features include:

- Electricity consumption
- Temperature
- Humidity
- Wind speed
- Calendar and time features
- Cyclical time features

The `Avg_Past_Consumption` column was excluded because its provenance was uncertain.

The classification dataset retained all 5,000 records.

### 5.3 Chronological data splitting

| Task | Training | Validation | Testing |
|---|---:|---:|---:|
| Forecasting | 3,465 | 743 | 743 |
| Anomaly classification | 3,500 | 750 | 750 |

Chronological splitting was used instead of random splitting to simulate predictions on future observations.

## 6. Electricity Consumption Forecasting

### 6.1 Objective

The objective was to predict the next 30-minute electricity consumption reading using current consumption, historical readings, environmental features, and time information.

### 6.2 Models evaluated

The following models were compared:

- Extra Trees Regressor
- Linear Regression
- Random Forest Regressor
- HistGradientBoosting Regressor
- Persistence Baseline

### 6.3 Validation results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Extra Trees | 0.133181 | 0.167566 | -0.002613 |
| Linear Regression | 0.133636 | 0.167821 | -0.005676 |
| Random Forest | 0.133699 | 0.169171 | -0.021916 |
| HistGradientBoosting | 0.136371 | 0.172140 | -0.058103 |
| Persistence Baseline | 0.192943 | 0.238088 | -1.024132 |

Extra Trees achieved the lowest validation MAE and was selected for final evaluation.

### 6.4 Final test evaluation

The selected Extra Trees model was trained on the combined training and validation data, containing 4,208 records, and evaluated on the untouched test set of 743 records.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence Baseline | 0.185504 | 0.229749 | -1.025489 |
| Extra Trees | **0.132424** | **0.163476** | **-0.025494** |

The model reduced MAE by approximately **28.61%** compared with the persistence baseline.

However, the negative R² indicates that the model does not explain the variation in test observations particularly well. Therefore, the improvement in MAE should not be interpreted as evidence of highly accurate forecasting.

### 6.5 Feature importance

The most influential forecasting features included:

1. Wind speed
2. Previous consumption reading (lag 1)
3. Consumption 48 intervals earlier (lag 48)
4. Consumption 4 intervals earlier (lag 4)
5. Temperature
6. Current electricity consumption
7. Consumption 2 intervals earlier (lag 2)
8. Humidity
9. Rolling mean over 48 readings
10. Consumption 8 intervals earlier (lag 8)

Feature importance indicates the model's relative reliance on input variables; it does not establish causal relationships.

### 6.6 Forecasting output files

- Model: `models/smart_meter/final_forecasting_model.pkl`
- Predictions: `results/smart_meter/forecasting/test_predictions.csv`
- Metrics: `results/smart_meter/forecasting/final_metrics.csv`
- Feature importance: `results/smart_meter/forecasting/feature_importance.csv`

## 7. Anomaly Classification

### 7.1 Objective

The objective was to classify each observation as Normal or Abnormal using the available features and the dataset's existing anomaly labels.

This is a supervised classification task, not an unsupervised anomaly detection system.

### 7.2 Models evaluated

The following classifiers were compared:

- Random Forest
- Extra Trees
- Logistic Regression

Random Forest was selected based on its validation Precision-Recall AUC.

### 7.3 Validation results

| Model | Precision | Recall | F1-score | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.5600 | 0.3111 | 0.4000 | 0.3830 | 0.7210 |
| Extra Trees | 0.2000 | 0.2889 | 0.2364 | 0.1951 | 0.7204 |
| Logistic Regression | 0.0458 | 0.5333 | 0.0844 | 0.0897 | 0.3810 |

### 7.4 Classification threshold optimization

The default classification threshold of 0.50 was not optimal for identifying abnormal records.

A threshold comparison was performed using validation data. A threshold of **0.35** was selected based on the validation F1-score.

At this threshold, validation results were:

- Precision: 0.4340
- Recall: 0.5111
- F1-score: 0.4694

The selected threshold was saved in:

`models/smart_meter/anomaly_threshold.json`

### 7.5 Final test evaluation

The Random Forest classifier was trained using the combined training and validation data, containing 4,250 records.

It was evaluated on the untouched test set of 750 records.

| Metric | Test Result |
|---|---:|
| Accuracy | 0.9440 |
| Precision | 0.4762 |
| Recall | 0.5000 |
| F1-score | 0.4878 |
| Balanced Accuracy | 0.7345 |
| PR-AUC | 0.3428 |
| ROC-AUC | 0.7372 |

### 7.6 Confusion matrix

| Actual / Predicted | Normal | Abnormal |
|---|---:|---:|
| Normal | 688 | 22 |
| Abnormal | 20 | 20 |

The classifier correctly identified 20 of the 40 abnormal test observations, while missing another 20. It also incorrectly flagged 22 normal observations.

Although accuracy was 94.4%, this value is influenced by the large proportion of normal observations. Precision, recall, F1-score, and the confusion matrix provide a more useful understanding of abnormal-class performance.

### 7.7 Feature importance

The most influential classification features were:

1. Electricity consumption
2. Wind speed
3. Temperature
4. Humidity
5. Day of the week
6. Hour
7. Hour cosine
8. Hour sine
9. Month
10. Weekend indicator

Electricity consumption was the most influential feature, with an importance of approximately 0.455.

### 7.8 Classification output files

- Model: `models/smart_meter/final_anomaly_model.pkl`
- Threshold: `models/smart_meter/anomaly_threshold.json`
- Predictions: `results/smart_meter/anomaly/test_predictions.csv`
- Metrics: `results/smart_meter/anomaly/final_metrics.csv`
- Feature importance: `results/smart_meter/anomaly/feature_importance.csv`

## 8. Diagnostic Visualizations

Six final diagnostic plots were generated.

| Visualization | File |
|---|---|
| Actual vs predicted consumption | `forecast_actual_vs_predicted.png` |
| Forecast error distribution | `forecast_error_distribution.png` |
| Forecast feature importance | `forecast_feature_importance.png` |
| Anomaly confusion matrix | `anomaly_confusion_matrix.png` |
| Anomaly feature importance | `anomaly_feature_importance.png` |
| Anomaly probability distribution | `anomaly_probability_distribution.png` |

All six plots are saved in:

`results/smart_meter/plots/`

## 9. Limitations

The following limitations should be considered:

1. The dataset contains only 5,000 observations, which limits the amount of training information.
2. Numeric variables are normalized, and their original physical units have not been confirmed.
3. The dataset covers approximately three and a half months, so long-term seasonal patterns cannot be established.
4. Forecasting R² is slightly negative on the test set, despite a lower MAE than the baseline.
5. The anomaly dataset is imbalanced, with only 5% abnormal observations.
6. The anomaly classifier detects only half of the abnormal test observations at the selected threshold.
7. The original provenance of `Avg_Past_Consumption` is unknown, so it was excluded to reduce potential leakage.
8. Feature importance does not establish causal relationships.

## 10. Conclusion

The Smart Meter Electricity Consumption dataset was successfully processed and used to develop two machine learning pipelines.

The Extra Trees forecasting model achieved a test MAE of 0.132424, improving upon the persistence baseline by approximately 28.61%. However, its negative R² highlights the difficulty of explaining test-set variation.

The Random Forest anomaly classifier achieved an F1-score of 0.4878 and recall of 0.50 on the untouched test set. It identified half of the abnormal observations, demonstrating useful but still limited classification performance.

The dataset's preprocessing, exploratory analysis, feature engineering, model training, final evaluation, and diagnostic visualization stages are complete.

The resulting models and outputs will form part of the larger **Predict Energy Consumption** project, which integrates multiple independent energy datasets into a unified system.

---

**Dataset 2 Status: Completed**
