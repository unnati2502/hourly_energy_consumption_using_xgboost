# PJME Energy Consumption Forecasting with XGBoost

Time series forecasting of hourly electricity load for the PJM East (PJME) region using gradient-boosted trees (XGBoost). The project covers exploratory data analysis, time-based feature engineering, outlier removal, and multi-horizon forecasting (1-hour, 12-hour, and 24-hour ahead) with model evaluation and feature importance analysis.

## Overview

The notebook walks through a complete workflow for forecasting energy demand:

1. **Data loading & visualization** — load hourly PJME load data and visualize the full time series.
2. **Train / validation / test split** — chronological split (train through 2013, validation 2014–2015, test 2016 onward) so the model is never evaluated on data it could have seen during training.
3. **Feature engineering** — derive calendar-based features (hour, day of week, quarter, month, year, day of year, day of month, week of year) from the datetime index.
4. **Exploratory analysis** — boxplots of load by hour and by month, distribution histograms, and outlier inspection.
5. **Outlier removal** — filter out anomalously low readings (< 19,000 MW) likely caused by sensor or reporting errors.
6. **Multi-horizon target creation** — shift the target variable to create 1-hour, 12-hour, and 24-hour ahead forecasting targets.
7. **Model training** — fit separate XGBoost regressors for each forecast horizon.
8. **Evaluation** — compute RMSE, MAE, and R² for each horizon.
9. **Visualization of results** — plot predictions against ground truth for the full series and for the held-out test period.
10. **Feature importance** — inspect which time-based features drive the model's predictions.

## Dataset

The project uses the **PJME hourly energy consumption** dataset (`PJME_hourly.csv`), containing hourly electricity load (in megawatts) for the PJM East region.

- Source: [Hourly Energy Consumption dataset on Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
- Columns: `Datetime`, `PJME_MW`

## Requirements

- Python 3.8+
- pandas
- numpy
- matplotlib
- seaborn
- xgboost
- scikit-learn

Install dependencies with:

```bash
pip install pandas numpy matplotlib seaborn xgboost scikit-learn
```

## Setup

1. Clone this repository and download the [PJME hourly dataset](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) from Kaggle.
2. Place `PJME_hourly.csv` in a `data/` folder in the project root (or wherever you prefer).
3. Update the data loading path in the notebook:

   ```python
   df = pd.read_csv('data/PJME_hourly.csv')
   ```

4. Launch the notebook:

   ```bash
   jupyter notebook XGBoost.ipynb
   ```

## Methodology

**Feature set:** Calendar-derived features only (hour, day of week, quarter, month, year, day of year, day of month, week of year) — no lagged load values, so the model relies purely on seasonality and calendar patterns to forecast demand.

**Forecast horizons:** Three separate models are trained, each predicting load further into the future:
- 1 hour ahead
- 12 hours ahead
- 24 hours ahead

**Evaluation metrics:**
- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- R² (coefficient of determination)

## Results

For each horizon, the notebook produces:
- Overlaid plots of true vs. predicted load across the full timeline
- Zoomed-in plots of true vs. predicted load on the test period only
- A feature importance chart showing which calendar features contribute most to prediction accuracy (in RMSE terms)

Forecast accuracy degrades as the horizon lengthens, which is expected — near-term (1-hour) predictions are consistently more accurate than 24-hour-ahead predictions.

## Future Improvements

- Add lagged load and rolling-window features to capture short-term autocorrelation
- Hyperparameter tuning (e.g., via `GridSearchCV` or `Optuna`)
- Cross-validation with multiple rolling train/test splits (walk-forward validation)
- Compare against other models (Prophet, LSTM, SARIMA) as baselines
- Incorporate exogenous variables such as weather or holidays

## License

Specify a license for your project (e.g., MIT) here.
