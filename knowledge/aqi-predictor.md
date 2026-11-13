# AQI Predictor — Gujranwala Air Quality Forecasting System

**One-line summary:**
An end-to-end machine learning system, built for 10 Pearls during my Data Science internship, that forecasts US AQI for Gujranwala, Pakistan, 24, 48 and 72 hours ahead. It uses horizon-specific CatBoost models (chosen after comparing Random Forest and XGBoost), Hopsworks for features and model registry, GitHub Actions pipelines, and a Streamlit dashboard with SHAP explanations.

**Context:**
10 Pearls internship project (not a personal project), July to September 2026.

**Problem (who has it, why it matters):**
Air pollution makes it hard for residents to anticipate air quality beyond the current reading. People need to know how conditions are likely to change over the coming days, not just the current snapshot. AQI Predictor combines historical AQI patterns, pollutant concentrations and weather to forecast short-term AQI specifically for Gujranwala.

**My role:**
I developed the system end to end: data collection and exploratory analysis, feature engineering, model comparison and tuning, training and prediction pipelines, Hopsworks integration, GitHub Actions automation, and the Streamlit dashboard with interactive charts and SHAP explanations.

**Stack:**
- Language: Python
- Data: Pandas, NumPy; Open-Meteo Weather and Air Quality APIs
- Models: CatBoost (final), XGBoost and Random Forest (compared), Scikit-learn
- Explainability: SHAP (TreeExplainer)
- Feature store and model registry: Hopsworks
- Dashboard: Streamlit, Plotly (EDA with Matplotlib and Seaborn)
- Automation: GitHub Actions

**Data:**
Hourly weather and air-quality observations for Gujranwala (1 January 2024 to 31 July 2026), 22,632 rows before lag and target construction. US AQI ranged from 57 to 355 (mean 143.8). PM2.5 had the strongest simple correlation with AQI (0.771).

**Architecture:**
1. Open-Meteo weather and air-quality data is fetched and merged on timestamp (UTC).
2. Feature engineering creates the model inputs: weather, pollutants, current US AQI, calendar features, AQI lags (1, 12, 24 hours), rolling averages (6, 12, 24 hours) and AQI change features. The production pipeline uses 26 features (see Feature set versions).
3. Features are stored in the Hopsworks Feature Store.
4. Three separate CatBoost regressors are trained for the 24, 48 and 72-hour targets (the target is US AQI shifted forward by the horizon), evaluated with a chronological 80/20 split using MAE, RMSE and R².
5. Models are registered in the Hopsworks Model Registry.
6. For a forecast, the prediction pipeline fetches the latest 48 hours of data, rebuilds the features, checks that required features exist and are non-null, downloads the models, and predicts each horizon (clipped at zero).
7. SHAP TreeExplainer computes feature contributions for each forecast.
8. The Streamlit dashboard shows forecast cards, health-risk labels, a trend chart and SHAP explanations.
9. GitHub Actions runs the backfill, hourly feature pipeline and daily training workflows.

**Feature set versions:**
- **Version 1 (model-comparison experiments in the notebook and the project report):** six weather variables, six pollutant variables, current US AQI, calendar fields (month, hour, day of week), AQI lags at 1, 6, 12 and 24 hours, and rolling AQI means over 6, 12 and 24 hours.
- **Version 2 (current production pipeline, 26 features):** the same weather and pollutant variables and current US AQI; calendar fields extended to year, month, day, day of week and hour; AQI lags at 1, 12 and 24 hours (the 6-hour lag was dropped); rolling means over 6, 12 and 24 hours; and two new AQI change features (`aqi_change` and `aqi_change_rate`).

The project report was written before this change, so its experiments and results describe Version 1. Metrics for the current Version 2 models are recorded in the Hopsworks model registry with each trained model.

**Key decisions and why:**
1. **Evidence-based model selection.** I started with a Random Forest baseline, compared XGBoost, then CatBoost, all on the same features and the same chronological split, so the comparison reflected the algorithm and not changes to the data. CatBoost gave the best overall results, with a small edge at 24 hours and a larger one at 48 and 72 hours.
2. **Hyperparameter tuning.** For the 24-hour CatBoost model I compared seven configurations (200 to 500 iterations, learning rate 0.03 to 0.05, depth 5 to 7). The best was 300 iterations, learning rate 0.05, depth 7 (MAE 15.143, RMSE 19.366, R² 0.6979). XGBoost was tuned the same way across six configurations; its best was 200 estimators, learning rate 0.03, depth 6 (R² 0.6888). Deployed configurations: 24h = 300 / 0.05 / 7; 48h and 72h = 200 / 0.05 / 6.
3. **Separate model per horizon.** Predicting 24 hours ahead is a different task from 72 hours ahead, so each horizon has its own target and configuration.
4. **Time-based features.** Lag and rolling AQI features give the models recent level and trend, not only instantaneous readings.
5. **Chronological evaluation.** The first 80% of each dataset is used for training and the last 20% for testing, preserving time order.
6. **Hopsworks.** Separates feature management from training and inference and versions the models.
7. **SHAP.** Each forecast comes with feature-level explanations instead of an unexplained number.
8. **GitHub Actions.** Backfill, feature ingestion and training run in CI, so the pipeline runs without manual steps.

**Results (model-comparison experiments on Version 1 features, chronological test split):**

| Model | Horizon | MAE | RMSE | R² |
|---|---|---|---|---|
| Random Forest (100 trees) | 24h | 16.164 | 20.585 | 0.6587 |
| XGBoost (baseline) | 24h | 15.398 | 19.707 | 0.6872 |
| XGBoost (best tuned) | 24h | 15.379 | 19.656 | 0.6888 |
| CatBoost (baseline) | 24h | 15.262 | 19.481 | 0.6943 |
| **CatBoost (tuned, deployed)** | 24h | **15.143** | **19.366** | **0.6979** |
| Random Forest | 48h | 21.593 | 26.780 | 0.4224 |
| XGBoost | 48h | 21.056 | 26.212 | 0.4467 |
| **CatBoost (deployed)** | 48h | **20.678** | **25.338** | **0.4829** |
| Random Forest | 72h | 23.346 | 28.689 | 0.3374 |
| XGBoost | 72h | 22.802 | 27.795 | 0.3780 |
| **CatBoost (deployed)** | 72h | **22.250** | **26.964** | **0.4147** |

Accuracy declines as the horizon grows (24h R² about 0.70, 48h about 0.48, 72h about 0.41), which is expected because uncertainty increases. A 300-iteration, depth-7 CatBoost experiment at 72 hours reached R² 0.4213, but the deployed 72-hour model uses the 200-iteration, depth-6 configuration. Tuning configurations were compared on the same held-out 20% test split (no separate validation split), so the reported test scores are slightly optimistic.

**What went wrong and how I fixed it:**
- **Backfill could not run reliably locally.** I moved the historical backfill into GitHub Actions and ran it manually once to populate history.
- **Import and package errors.** Running pipelines as modules exposed top-level imports; I changed them to package-relative imports, and made the dashboard add the repository root to the path so Streamlit could find the `src` package.
- **Configuration mismatch.** The pipeline expected latitude and longitude from a config module while the workflow supplied them as environment variables; I aligned the configuration. A deployment state with missing coordinates (0, 0) showed why configuration should be validated before requests.
- **Model download conflict.** Repeated forecasts collided with a model already in the download directory, and the Hopsworks download method did not accept an overwrite argument. The fix was to remove the downloaded-models directory and recreate horizon-specific folders.
- **Open-Meteo rate limiting (HTTP 429)** on the live app, which highlighted the need for validated configuration and careful request handling.
- **Dashboard issues.** Raw HTML rendered instead of forecast cards, and a KeyError occurred when the prediction function changed from a tuple to a dictionary. I switched to native Streamlit components and made the return format explicit.
- **Scheduled workflow delays.** The hourly GitHub Actions job ran only every few hours without any failures, because GitHub's scheduler is not real-time and can delay or skip runs. I distinguished this from a pipeline failure and adjusted the interval.

**What I would do differently:**
- Add a naive persistence baseline (predict that AQI stays the same) to show clearly how much the models improve on it.
- Add a separate validation split or rolling-window time-series cross-validation, so tuning does not use the test split.
- Compare additional approaches, including LightGBM, statistical time-series baselines and sequence models.
- Add prediction intervals instead of only point forecasts.
- Record evaluation results for every retraining run and promote a new model only when it beats the current one.
- Add data-quality monitoring and alerts for incomplete API responses.
- Extend to other Pakistani cities where reliable data exists.

**Links:**
- Repository: https://github.com/farajarshad01/AQI-Predictor
- Live demo: https://aqi-predictor-system.streamlit.app/ (backup: https://aqi-predictor-basic.streamlit.app/)
- Technical report: https://github.com/farajarshad01/AQI-Predictor/blob/main/Report-AQI.pdf
