# Dataset 1: Individual Household Electric Power Consumption

## 1. Dataset overview

**Source:** UCI Machine Learning Repository  
**Dataset:** Individual Household Electric Power Consumption  
**Sampling frequency:** One measurement per minute  
**Original period:** December 2006 – November 2010  
**Original records:** 2,075,259  
**Original columns:** 9  

The dataset contains household electricity measurements, including global active power, reactive power, voltage, global intensity, and three sub-metering measurements.

## 2. Data cleaning

The raw dataset contained 25,979 rows with missing measurement values, represented by `?`.

The cleaning process:
- Parsed the date and time into timestamps.
- Checked for duplicate timestamps.
- Interpolated only short missing gaps of up to five minutes.
- Removed rows belonging to longer missing gaps.
- Retained the original measurement columns.

| Cleaning metric | Result |
|---|---:|
| Original records | 2,075,259 |
| Missing measurement rows | 25,979 |
| Rows interpolated | 76 |
| Rows removed | 25,903 |
| Final cleaned records | 2,049,356 |
| Remaining missing measurement values | 0 |

Long missing periods were not interpolated to avoid inventing large amounts of consumption data.

## 3. Exploratory data analysis

The average global active power was approximately **1.0916 kW**.

Key observations:
- Average consumption was highest around 8 PM.
- Average consumption was lowest around 4 AM.
- Global active power had a very strong positive correlation with global intensity (approximately 0.999).
- Global active power also had positive correlations with sub-metering measurements.
- Voltage had a negative correlation with global active power (approximately -0.400).

Five EDA charts were generated:
- Hourly consumption
- Daily consumption
- Monthly consumption
- Correlation heatmap
- Consumption distribution

## 4. Forecasting objectives

Three exact future-point forecasting horizons were developed:

| Forecast horizon | Target |
|---|---|
| 1 minute | Active power one minute after the forecast origin |
| 1 hour | Active power 60 minutes after the forecast origin |
| 24 hours | Active power 1,440 minutes after the forecast origin |

These targets represent future point measurements, not average consumption over the corresponding periods.

## 5. Feature engineering

A total of 17 input features were created:

**Historical lag features**
- lag_1
- lag_5
- lag_15
- lag_60
- lag_1440

**Rolling statistics**
- rolling_mean_5
- rolling_mean_15
- rolling_mean_60

**Calendar features**
- hour
- day_of_week
- day_of_month
- month
- is_weekend

**Cyclical features**
- hour_sin
- hour_cos
- weekday_sin
- weekday_cos

The input features use historical consumption and calendar information. Contemporaneous measurements such as global intensity were excluded to avoid using measurements that would not necessarily be available at the intended forecasting point.

## 6. Chronological data splitting

The datasets were split chronologically into:
- 70% training
- 15% validation
- 15% testing

An embargo was applied between the splits to prevent future target timestamps from crossing into the next split.

| Horizon | Training records | Validation records | Test records |
|---|---:|---:|---:|
| 1 minute | 1,438,691 | 303,034 | 295,728 |
| 1 hour | 1,438,137 | 302,848 | 295,601 |
| 24 hours | 1,432,120 | 298,501 | 292,634 |

The test set was reserved for final evaluation.

## 7. Models developed

Two machine-learning algorithms were trained:
1. Ridge Regression
2. HistGradientBoosting Regressor

Baseline comparisons were also performed using persistence and seasonal-naive predictions.

Hyperparameter tuning tested three HistGradientBoosting configurations. The selected configurations were:

| Horizon | Configuration | Iterations | Leaf nodes | Learning rate |
|---|---|---:|---:|---:|
| 1 minute | C | 200 | 31 | 0.08 |
| 1 hour | C | 200 | 31 | 0.08 |
| 24 hours | A | 100 | 15 | 0.08 |

Selection was based on validation MAE.

## 8. Final test results

The following metrics were calculated using the untouched test sets.

| Horizon | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| 1 minute | Persistence | 0.119598 | 0.317783 | 0.865231 |
| 1 minute | Ridge | 0.141844 | 0.302411 | 0.877954 |
| 1 minute | HistGradientBoosting C | 0.124501 | 0.280517 | 0.894986 |
| 1 hour | Persistence | 0.586677 | 0.935026 | -0.166407 |
| 1 hour | Seasonal naive | 0.701785 | 1.054802 | -0.484379 |
| 1 hour | Ridge | 0.546817 | 0.765834 | 0.217522 |
| 1 hour | HistGradientBoosting C | 0.486374 | 0.707064 | 0.333008 |
| 24 hours | Persistence | 0.671878 | 1.027503 | -0.406490 |
| 24 hours | Seasonal naive | 0.687469 | 1.044832 | -0.454331 |
| 24 hours | Ridge | 0.593666 | 0.800565 | 0.146185 |
| 24 hours | HistGradientBoosting A | 0.539770 | 0.759293 | 0.231950 |

### 8.1 Best results by horizon

- **1 minute:** Persistence achieved the lowest MAE, while HistGradientBoosting achieved better RMSE and R².
- **1 hour:** HistGradientBoosting C achieved the best results among the evaluated models.
- **24 hours:** HistGradientBoosting A achieved the best results among the evaluated models.

The 24-hour model has a relatively modest R², indicating that longer-term consumption remains challenging to predict.

## 9. Generated output files

### Processed datasets
- `household_power_consumption_cleaned.csv`
- `household_features_1min.csv`
- `household_features_1hour.csv`
- `household_features_24hours.csv`

### Trained models
- Ridge models for all three horizons
- Initial HistGradientBoosting models for all three horizons
- Tuned candidate models for all three horizons

### Evaluation results
- `split_summary.csv`
- `baseline_results.csv`
- `model_results.csv`
- `tuning_results.csv`
- `best_tuning_results.csv`
- `test_results.csv`

### Visualizations
- Five EDA charts
- Three test MAE comparison charts
- Three actual-versus-predicted charts
- Three residual-distribution charts

## 10. Conclusion

The first dataset pipeline successfully progressed from raw household electricity measurements to cleaned data, exploratory analysis, feature engineering, chronological splitting, baseline evaluation, model training, hyperparameter tuning, and final testing.

HistGradientBoosting provided the strongest overall results for the one-hour and 24-hour forecasting tasks. For one-minute forecasting, persistence remained competitive and achieved the lowest test MAE.

This dataset establishes the first completed forecasting pipeline for the Predict Energy Consumption project.