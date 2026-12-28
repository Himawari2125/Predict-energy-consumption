
# Dataset 1: Individual Household Electric Power Consumption

## 1. Dataset Overview

- Source: UCI Individual Household Electric Power Consumption
- File: household_power_consumption.txt
- Original records: 2,075,259
- Original columns: 9
- Time period: December 2006 – November 2010
- Original frequency: Minute-level measurements

## 2. Data Preprocessing

The original dataset contained missing measurements in all seven numeric columns.

Preprocessing included:
- Combining Date and Time into a datetime index.
- Interpolating short missing gaps.
- Aggregating minute-level readings into hourly averages.
- Retaining hours with at least 45 valid active-power readings.
- Removing records without valid target measurements.

Processed dataset:
- Records: 34,151
- Features: 7
- Missing values: 0

## 3. Exploratory Data Analysis

Key observations:
- Average active power: approximately 1.092 kW.
- Maximum hourly average: approximately 6.561 kW.
- Peak average consumption: 8 PM.
- Lowest average consumption: 4 AM.
- Saturday had the highest average weekday consumption.

## 4. Feature Engineering

The forecasting target is the next hour's Global_active_power.

Features include:
- Current electrical measurements.
- Historical lag features.
- Rolling averages.
- Hour, weekday, month and weekend indicators.
- Cyclical time encodings using sine and cosine.

Total input features: 24.

## 5. Dataset Splitting

Chronological splitting was used to preserve time order.

| Split | Records |
|---|---:|
| Training | 23,643 |
| Validation | 5,066 |
| Testing | 5,067 |

## 6. Model Comparison

The following models were evaluated:
- Linear Regression
- Random Forest
- Extra Trees
- Gradient Boosting
- HistGradientBoosting

HistGradientBoosting achieved the best initial validation performance.

## 7. Hyperparameter Tuning

The best configuration was:

- max_iter: 300
- learning_rate: 0.03
- max_leaf_nodes: 45
- l2_regularization: 5.0
- min_samples_leaf: 30

Validation metrics:
- MAE: 0.3492 kW
- RMSE: 0.5097 kW
- R²: 0.6738

## 8. Final Test Evaluation

The final model was retrained on the combined training and validation datasets and evaluated on the untouched test set.

| Metric | Persistence Baseline | Final Model |
|---|---:|---:|
| MAE | 0.3868 | 0.3058 |
| RMSE | 0.5849 | 0.4449 |
| R² | 0.3236 | 0.6088 |

The final model reduced MAE by approximately 20.93% compared with the persistence baseline.

## 9. Visualizations

Four diagnostic plots were generated:
1. Actual vs predicted time series.
2. Actual vs predicted scatter plot.
3. Prediction error distribution.
4. Prediction error by hour of day.

## 10. Conclusion

The first dataset pipeline successfully processes household electricity measurements and forecasts next-hour active power consumption.

The tuned HistGradientBoosting model achieved a test MAE of 0.3058 kW and an R² of 0.6088.

This completes the first dataset's independent preprocessing, analysis, model development and evaluation.
