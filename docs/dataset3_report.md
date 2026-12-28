
# Dataset 3: London Homes Energy Data

## 1. Introduction

The London Homes Energy dataset contains daily electricity consumption readings from residential households in London.

The objective was to develop a machine learning model capable of forecasting the next day's electricity consumption using historical household readings and calendar information.

Dataset source:
https://www.kaggle.com/datasets/emmanuelfwerr/london-homes-energy-data

## 2. Dataset Overview

- Original records: 3,510,433
- Unique households: 5,566
- Date range: 23 November 2011 to 28 February 2014
- Columns: LCLid, Date, KWH
- Target: Next-day household electricity consumption (KWH)

The dataset contained no missing values or duplicate rows. Zero readings were retained because they may represent genuine zero consumption.

## 3. Data Cleaning and Selection

Households were selected using date completeness.

Selection criteria:
- At least 400 daily readings.
- At least 99% date completeness between the household's first and last recorded dates.

Results:
- Eligible households initially examined: 5,348
- Households selected: 5,299
- Households excluded: 49
- Retained daily readings: 3,419,738
- Retained zero readings: 13,546

No artificial consumption values were inserted.

## 4. Exploratory Data Analysis

EDA revealed seasonal variation in electricity consumption.

Important findings:
- Average daily household consumption across observed records: approximately 10.36 kWh.
- Winter months generally showed higher consumption.
- Summer months generally showed lower consumption.
- Household consumption varied substantially.
- Some households had unusually high average readings and were retained for further analysis.

The daily population of reporting households varied over time, so aggregate daily averages should not be interpreted as a fixed household cohort.

## 5. Feature Engineering

A next-calendar-day forecasting target was created.

Sixteen model features were developed:

### Consumption features
- Current KWH
- Lag 1 day
- Lag 7 days
- Lag 14 days
- Lag 30 days
- Rolling mean of 7 readings
- Rolling mean of 14 readings
- Rolling mean of 30 readings

### Calendar features
- Target day of week
- Target month
- Target day
- Weekend indicator
- Cyclical day-of-week features
- Cyclical month features

Calendar lags were retained only when the corresponding historical date existed.

Missing historical features were preserved as missing values.

## 6. Dataset Splitting

Chronological splitting was used to prevent random mixing of past and future observations.

| Split | Records |
|---|---:|
| Training | 2,138,203 |
| Validation | 644,609 |
| Testing | 630,889 |
| Total | 3,413,701 |

Date ranges:

- Training: 24 November 2011 – 24 June 2013
- Validation: 25 June 2013 – 26 October 2013
- Testing: 27 October 2013 – 28 February 2014

## 7. Model Development

Three forecasting approaches were evaluated:

1. Persistence baseline: predicts the next day's consumption using the current reading.
2. Seven-day seasonal baseline: uses consumption from the same weekday in the previous week.
3. HistGradientBoosting Regressor: a gradient boosting machine learning model.

Final model configuration:

- max_iter: 120
- learning_rate: 0.08
- max_leaf_nodes: 31
- min_samples_leaf: 50
- l2_regularization: 1.0
- random_state: 42

## 8. Validation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence | 1.7981 | 3.0135 | 0.7957 |
| 7-day seasonal | 2.2752 | 3.9179 | 0.6547 |
| HistGradientBoosting | 1.5399 | 2.5683 | 0.8516 |

HistGradientBoosting achieved the best validation performance.

## 9. Final Test Results

The final model was retrained using training and validation records and evaluated on the untouched test set.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Persistence | 2.5681 | 4.4759 | 0.8064 |
| 7-day seasonal | 3.1722 | 5.8237 | 0.6721 |
| HistGradientBoosting | 2.2156 | 4.0603 | 0.8407 |

The final model achieved a 13.73% MAE improvement over the persistence baseline.

## 10. Diagnostic Analysis

Five diagnostic visualizations were generated:

1. Actual versus predicted consumption.
2. Prediction error distribution.
3. Monthly forecasting error.
4. Household-level prediction timeline.
5. Distribution of household-level MAE.

Household-level findings:

- Households evaluated: 5,141
- Mean household MAE: 2.2250 kWh
- Median household MAE: 1.7251 kWh
- 75th percentile household MAE: 2.7845 kWh
- Maximum household MAE: 32.6420 kWh

The results indicate variation in prediction quality across households.

## 11. Project Files

### Processed datasets
- datasets/processed/london_homes/eligible_households.csv
- datasets/processed/london_homes/forecasting/train.csv
- datasets/processed/london_homes/forecasting/validation.csv
- datasets/processed/london_homes/forecasting/test.csv

### Trained model
- models/london_homes/final_forecasting_model.pkl

### Evaluation results
- results/london_homes/forecasting/final_metrics.csv
- results/london_homes/forecasting/final_model_comparison.csv
- results/london_homes/forecasting/test_predictions.csv

### Diagnostic charts
- actual_vs_predicted.png
- prediction_error_distribution.png
- monthly_mae.png
- household_prediction_timeline.png
- household_mae_distribution.png

## 12. Limitations

1. Forecasting performance varies across individual households.
2. The dataset contains missing historical dates for some households.
3. Extreme consumption values can increase prediction errors.
4. The seven-day seasonal baseline performed worse than persistence.
5. Results represent this dataset and period and may not generalize to all residential energy systems.
6. Household identifiers were not used as direct model features.

## 13. Conclusion

The London Homes Energy dataset was successfully processed and used to develop a next-day household electricity forecasting model.

HistGradientBoosting achieved a test MAE of 2.2156 kWh, RMSE of 4.0603 kWh and R² of 0.8407.

It improved MAE by 13.73% compared with the persistence baseline.

The project demonstrates how historical household consumption and calendar information can support residential energy forecasting.

Dataset 3 is complete.
