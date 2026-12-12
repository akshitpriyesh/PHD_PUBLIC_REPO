# DALTON H1 CO₂ Forecasting: Technical Interview Guide

## 1. Scope

This guide explains the two focused notebooks:

- [Focused machine-learning experiment](./codes/notebooks/site_h1_focused_co2_forecasting.ipynb)
- [Statistical time-series experiment](./codes/notebooks/site_h1_statistical_timeseries.ipynb)

The shared research setting is short-term indoor CO₂ prediction for DALTON Site H1, sensor ID 42 (Bedroom beside). The notebooks answer different technical questions and use different forecast protocols. The reported results must not be ranked against one another without first aligning preprocessing, forecast horizon, and information available at prediction time.

The experiment report is [DALTON_Site_H1_CO2_Forecasting_Experiment_Report.pdf](./DALTON_Site_H1_CO2_Forecasting_Experiment_Report.pdf). The exploratory source notebook is [site_h1_timeseries_forecasting.ipynb](./codes/notebooks/site_h1_timeseries_forecasting.ipynb).

## 2. Dataset and preprocessing

### Measurements

The processed DALTON sensor CSVs contain a timestamp (`ts`), sensor measurements, identifiers, and quality-related fields. The ten measured inputs used in the multivariate experiment are:

| Variable | Meaning / common unit |
|---|---|
| `T` | Temperature, °C |
| `H` | Relative humidity, % |
| `PMS1`, `PMS2_5`, `PMS10` | Particulate matter concentrations, µg/m³ |
| `CO2` | Carbon dioxide, ppm; also the prediction target |
| `NO2` | Nitrogen dioxide, ppb |
| `CO` | Carbon monoxide, ppm |
| `VoC` | Volatile organic compounds, ppb |
| `C2H5OH` | Ethyl alcohol, ppb |

### 15-minute aggregation

The raw readings are approximately one-second observations. Both focused notebooks resample to 15-minute bins. A bin represents up to 900 seconds, and the experiment requires at least 720 valid observations per used channel:

\[
720/900 = 0.80
\]

Thus a retained bin needs 80% coverage. This reduces sensitivity to partially observed intervals while keeping a regular time step for lag construction and seasonal periods.

### Preprocessing paths in the focused notebooks

The focused ML notebook and the statistical notebook's SARIMAX path mark a raw row missing when **all ten** measurement values equal zero. A zero in only one channel is retained if another channel is nonzero. After resampling, the multivariate path keeps a 15-minute bin only if **every** feature has at least 720 valid readings.

This is an operational cleaning rule, not proof that each all-zero row is a sensor failure. It can discard legitimate all-zero readings if they occur; conversely, it does not detect every possible faulty reading.

### Important preprocessing distinction

The focused statistical notebook's ARIMA/SARIMA path reproduces the original univariate CO₂ filtering: it keeps `Valid == 1` and `Valid_CO2 == 1`, then requires at least 720 valid CO₂ readings per bin. That differs from the ten-feature all-zero rule used by the ML and SARIMAX paths. Both paths select the same 2,130 timestamps, but the bin values can differ.

### Continuous segment selection

The focused notebooks select the longest continuous complete segment:

- 2,130 15-minute observations
- 3 June 2023 17:45 through 25 June 2023 22:00

Gaps are not interpolated for the forecasting windows. A window crossing a missing interval would incorrectly treat measurements separated in time as adjacent.

## 3. Shared time split

The boundaries are chronological:

| Split | Target timestamps | Role |
|---|---|---|
| Train | Through 18 June 2023 23:45 | Fit model parameters |
| Validation | 19 June 00:00 through 23 June 23:45 | Model comparison / diagnostics |
| Test (ML notebook) | From 24 June 00:00 through 25 June 22:00 | Final ML evaluation |

The statistical notebook evaluates on the 480-bin validation period; it does not provide an equivalent separate final test-period comparison. Avoid describing its validation scores as held-out test performance.

## 4. Machine-learning notebook

### Prediction problem and data shape

The ML task predicts CO₂ one 15-minute step ahead using the prior eight 15-minute observations. For target time \(t\):

\[
X_t = [x_{t-8}, \ldots, x_{t-1}], \qquad y_t = CO2_t
\]

where each \(x\) contains the ten measurements. The lookback is two hours; the target is 15 minutes after the last input row.

Across the selected 2,130-bin segment, this creates \(2,130-8=2,122\) windows:

- Multivariate input shape before flattening: `(2122, 8, 10)`
- Flattened model input: 80 predictors per sample
- CO₂-only input: 8 historical CO₂ values per sample
- Target: one scalar CO₂ value in ppm

### Why compare four predictors?

1. **Multivariate Gradient Boosting:** tests whether the other nine channels add predictive information beyond CO₂ history.
2. **CO₂-only Gradient Boosting:** ablation that isolates the predictive contribution of recent CO₂ values.
3. **Multivariate Random Forest:** a bagged-tree benchmark using the same ten-channel input windows.
4. **Persistence:** predicts the next value using the most recent CO₂ observation:

\[
\hat{y}_t = CO2_{t-1}
\]

Persistence is a strong, interpretable short-horizon baseline when a series changes gradually. A complex model should demonstrate value beyond it.

### Gradient Boosting principle

The notebook uses `GradientBoostingRegressor` with squared-error loss. Gradient boosting builds an additive predictor in stages:

\[
F_M(x) = F_0(x) + \eta \sum_{m=1}^{M} h_m(x)
\]

Here:

- \(F_0\) is the initial constant prediction, typically the training-target mean for squared error.
- \(h_m\) is a shallow decision tree fitted to reduce the current residual-related loss.
- \(\eta\) is the learning rate, which shrinks each tree's contribution.
- \(M\) is the number of boosting stages.

Under squared-error loss, the negative gradient is proportional to the residual \(y-F_{m-1}(x)\). Each next tree learns how to correct errors made by the current ensemble. The trees are added sequentially, unlike a random forest's independently fitted trees.

The fixed configuration is:

| Parameter | Value | Effect |
|---|---:|---|
| `n_estimators` | 100 | Number of sequential trees |
| `learning_rate` | 0.05 | Shrinks each tree's contribution |
| `max_depth` | 2 | Restricts tree interaction complexity |
| `min_samples_leaf` | 3 | Requires at least three samples in a leaf |
| `random_state` | 42 | Makes randomized implementation details repeatable |

The same configuration is used for the multivariate and CO₂-only models. It is not tuned on the test set.

### Random Forest principle

The focused notebook also fits a `RandomForestRegressor` with 200 trees, `max_depth=10`, `min_samples_leaf=2`, `max_features=0.8`, and seed 42. Each tree is trained on a bootstrap sample and considers a random subset of features at splits; averaging their predictions reduces variance relative to a single tree. The forest is a reported benchmark, not the controlled multivariate-versus-CO₂-only ablation.

### Scaling and leakage control

For reproducibility, each input feature is standardized using training windows only:

\[
z = (x-\mu_{\text{train}})/\sigma_{\text{train}}
\]

The scaler is fit after flattening the training windows and then applied to validation and test inputs. Targets remain in ppm. Scaling is generally unnecessary for tree splits because a monotonic scaling of one feature does not change its possible rank-based partitions; it is retained to match the recorded experiment.

Sliding windows overlap, so interior training timestamps appear repeatedly in the flattened scaler input. This affects the estimated scaling statistics' weighting, but it does not expose validation or test values to scaler fitting. No future target is included in a sample's input window.

### Rolling one-step evaluation

Samples are assigned to splits by their **target timestamp**, not by a random split. During the test period, each forecast uses the preceding eight observed rows. As time advances, the immediately preceding actual measurements become available in subsequent input windows. Model parameters remain fitted on training data; test targets are not used to fit the model.

This is a rolling one-step-ahead evaluation, not a single forecast made once for the whole five-day test interval. The test calculation assumes the sensor's past measurements are available at each prediction time. In practice, covariate availability and sensor latency should be stated explicitly.

### Reported ML results

The report's final Sensor 42 experiment records:

| Model | Test MAE (ppm) | Test RMSE (ppm) | Test R² |
|---|---:|---:|---:|
| Multivariate Gradient Boosting | 7.6449 | 13.1439 | 0.7176 |
| CO₂-only Gradient Boosting | 7.6533 | 13.1155 | 0.7188 |
| Multivariate Random Forest | 7.8734 | 13.6924 | 0.6935 |
| Persistence | 7.9204 | 13.8424 | 0.6868 |

The multivariate model's MAE is only about 0.0084 ppm lower than the CO₂-only model; the CO₂-only model has slightly lower RMSE. These differences are practically tiny. The result supports a narrow conclusion: for this sensor, split, and horizon, the additional channels did not show a meaningful predictive gain over CO₂ history alone.

The report also gives Gradient Boosting feature importance summed across lags. CO₂ accounts for about 0.994 of the multivariate model's split-based importance. This is a description of how this fitted model used its inputs, **not a causal effect** and not proof that other measurements are generally irrelevant.

The paired test-set comparison between the two Gradient Boosting models reports a mean absolute-error difference of -0.0084265 ppm (multivariate minus CO₂-only), ordinary bootstrap 95% interval [-0.1082, 0.0934], and paired t-test p=0.871194. Consecutive 15-minute errors may be dependent, so these observation-level methods can understate uncertainty.

### Strengths and limitations

**Strengths**

- Simple, relevant CO₂-only ablation directly tests incremental sensor value.
- Persistence makes the result interpretable relative to a simple baseline.
- Chronological target-time splits avoid random time-series leakage.
- The test-set metrics are in physical units (ppm).

**Limitations**

- One sensor, one segment, one test period, and one 15-minute horizon.
- Gradient-boosted trees extrapolate poorly beyond learned response ranges and can miss abrupt spikes.
- Feature importance can be biased by feature distribution, correlation, and split opportunities; it is not causal.
- The ML and statistical notebooks do not share the same forecast protocol, so their scores are not directly comparable.
- The report's observation-level paired test/bootstrap for the two Gradient Boosting models does not preserve temporal dependence; the effective uncertainty may be understated.

### Separate five-sensor benchmark

The notebook `clean_site_h1_five_sensor_15m_benchmark.ipynb` restores the pooled 15-minute results for sensors 41–45. It keeps two experiments separate:

- **Univariate:** CO₂ validity flags and at least 720 valid CO₂ readings per bin; 15,840 grid bins with 14,177 valid bins.
- **Multivariate:** all-ten-channel-zero exclusion and at least 720 valid readings in every feature; 14,187 retained bins.

Both use eight observed 15-minute lags and date-based train/validation/test splits. Their preprocessing differs, so the two model tables are historical benchmarks rather than a controlled ablation. The test partitions each contain 1,440 predictions.

## 5. Statistical time-series notebook

### What differs from the ML task?

The statistical notebook fits models to an ordered CO₂ series rather than flattening eight-step windows into a tabular supervised-learning matrix. It explicitly distinguishes two protocols:

1. Its ARIMA candidate reference table fits each model through 18 June 23:45 and forecasts all 480 validation bins from that fixed origin.
2. Its ARIMA(2,0,0) reproduction refits after each newly observed validation value and makes a one-step forecast, matching the original exploratory code.
3. SARIMA and SARIMAX forecast all 480 validation bins from one fixed origin; SARIMAX holds future exogenous inputs at the last training values.

The fixed-origin path can flatten as forecast errors accumulate. Rolling one-step evaluation has the benefit of actual observations becoming available at each step, so its score answers a different forecasting question.

### Stationarity and ADF

Classical ARIMA-family models are usually specified for a stationary process after differencing. Stationarity informally means that key distributional properties such as mean, variance, and autocovariance do not change with time.

The Augmented Dickey–Fuller (ADF) test tests a unit-root null. A small p-value is evidence against that null under the test specification; it is not proof that every aspect of the process is stationary. The notebook applies ADF to the training CO₂ series and to its 96-bin seasonal difference. The report records:

- Original training series: ADF statistic about -6.284, p about \(3.73 \times 10^{-8}\).
- After seasonal difference at lag 96: statistic about -3.708, p about 0.004.

At 15-minute frequency, \(96\) samples represent 24 hours. Seasonal differencing is:

\[
\nabla_{96} y_t = y_t-y_{t-96}
\]

It removes a repeating daily level component if one is present. It can also over-difference or amplify noise if applied without evidence.

### ACF and PACF

- **ACF:** correlation between \(y_t\) and \(y_{t-k}\), including indirect dependence through intermediate lags.
- **PACF:** correlation at lag \(k\) after accounting for shorter lags.

They help identify candidate autoregressive and moving-average structure. The report describes strong short-lag dependence and ACF peaks around lags 96 and 192. ACF/PACF plots suggest candidate orders; they do not prove that a particular ARIMA order is correct.

### ARIMA(p,d,q)

ARIMA combines:

- \(p\): autoregressive order, number of past differenced values used.
- \(d\): ordinary differencing order.
- \(q\): moving-average order, number of past innovations used.

For example, a stationary AR(2) can be written in mean-centered form as:

\[
y_t-\mu = \phi_1(y_{t-1}-\mu)+\phi_2(y_{t-2}-\mu)+\epsilon_t
\]

subject to the model's stationarity assumptions. In the equivalent intercept form, \(c=\mu(1-\phi_1-\phi_2)\). Be careful when interpreting a software summary's `const`: implementations can parameterize a trend as the process mean rather than this algebraic intercept. A moving-average term instead uses past innovations \(\epsilon_{t-j}\); these are model errors, not simply past observed values.

The original notebook considered six low-order candidates: (1,0,0), (2,0,0), (3,0,0), (1,0,1), (2,0,1), and (3,0,1). Small orders keep the search tractable and are consistent with the training PACF's strongest short lags. AIC/BIC balance likelihood fit with a complexity penalty; validation error measures forecast performance under a specified horizon. Neither criterion alone establishes generalization.

### SARIMA(p,d,q)(P,D,Q,s)

SARIMA adds autoregressive, differencing, and moving-average terms at a seasonal period \(s\). Here:

- \(s=96\): one day at 15-minute resolution.
- \((P,D,Q)\): seasonal AR order, seasonal differencing order, and seasonal MA order.

An operator form is:

\[
\phi(B)\Phi(B^s)(1-B)^d(1-B^s)^D y_t
= c+\theta(B)\Theta(B^s)\epsilon_t
\]

where \(B y_t=y_{t-1}\), and the non-seasonal and seasonal polynomials encode their respective lags.

The notebook tests a seasonal AR model without seasonal differencing, then a model with \(D=1\):

- SARIMA(1,0,0)(1,0,0,96)
- SARIMA(2,0,0)(1,1,0,96)

Seasonal differencing was motivated by the ADF test on \(y_t-y_{t-96}\). In the report, seasonal differencing substantially improved the tested seasonal specification. It does not imply that daily patterns are fully captured: residual ACF/Ljung–Box results still showed remaining dependence.

### SARIMAX and exogenous variables

SARIMAX extends the ARIMA/state-space framework with external predictors. In the experiment, the external predictors are one-bin lags of temperature and humidity:

\[
x_t = [T_{t-1}, H_{t-1}]
\]

The regression component contributes \(\beta^\top x_t\), while autoregressive/seasonal terms model remaining temporal dependence. Lagging the covariates aligns them with information available before the CO₂ target time; using same-time or future values without a deployment-time availability argument could leak information.

For a fixed-origin 480-step forecast, future values of \(T_{t-1}\) and \(H_{t-1}\) are unknown. The reported workflow holds both covariates at their final training values for every validation step. This makes the prediction executable without future covariate forecasts, but is a restrictive assumption and can produce an unrealistically flat trajectory. A stronger operational experiment would forecast or otherwise legitimately obtain future covariates.

The report documents both a non-seasonal SARIMAX(2,0,0) and a seasonal SARIMAX(2,0,0)(1,1,0,96). The focused statistical notebook currently fits the seasonal version. The seasonal fit was reported to take about 12 minutes in the experiment environment.

### Residual diagnostics

Residuals are \(e_t=y_t-\hat y_t\) on the fitted training sample. Useful checks include:

- **Residual ACF:** whether linear serial dependence remains.
- **Ljung–Box:** joint test that autocorrelations up to selected lags are zero.
- **Jarque–Bera:** test based on skewness and kurtosis for normality.
- **Heteroskedasticity checks:** whether residual variance changes over time.

The report's ARIMA residuals retained strong autocorrelation, heavy tails, and heteroskedasticity. A statistically significant diagnostic does not automatically make a model useless, but it limits claims that the model has captured the full data-generating process and may affect interval calibration or inference.

## 6. Metrics: what they say and do not say

For actuals \(y_i\), predictions \(\hat y_i\), and \(n\) evaluated points:

\[
\mathrm{MAE}=\frac{1}{n}\sum_i|y_i-\hat y_i|
\]

MAE is the average absolute error and is robust to large errors relative to RMSE.

\[
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_i(y_i-\hat y_i)^2}
\]

RMSE penalizes large misses more strongly. A small number of CO₂ spikes can substantially increase it.

\[
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
\]

R² compares squared error against a constant predictor equal to the evaluation-set mean. It can be negative when predictions are worse than that baseline. R² is not the fraction of variance causally “explained.”

Always attach the following to a metric: target units, sensor/site, horizon, test/validation dates, preprocessing, and forecast protocol.

## 7. Critical reproducibility discrepancy

Do not quote the time-series values without checking the code path:

1. The PDF reports ARIMA(2,0,0) validation MAE 4.7756 ppm, RMSE 7.8224 ppm, R² 0.8438, and labels the scores fixed-origin.
2. The archived ARIMA candidate loop refits after each observed validation value and predicts one step. That is rolling one-step evaluation, not one five-day fixed-origin forecast.
3. The cleaned statistical notebook now reconstructs the original `Valid`/`Valid_CO2` CO₂ series and separately computes both protocols. Under the original rolling procedure and the project environment, the ARIMA(2,0,0) score reproduces the PDF value; the fixed-origin score is much higher.
4. The PDF's ARIMA protocol description should therefore be corrected. Keep this distinction visible rather than tuning settings to force agreement.
5. SARIMAX continues to use the multivariate complete-bin preprocessing because it needs temperature and humidity covariates; its score is not a pure apples-to-apples comparison with univariate ARIMA.

These are not merely formatting differences: protocol and preprocessing change the forecasting problem. Before a publication comparison, decide on one target-series definition and one evaluation protocol, rerun every model under them, and preserve the resulting predictions with exact environment versions.

## 8. Interview questions and concise technical answers

### Why not use a random train/test split?

Randomly assigning time windows can put later observations in training and earlier observations in test, leaking temporal regimes and violating deployment order. Chronological splits better simulate forecasting unseen future time. Overlapping windows also make random splits especially prone to sharing nearly identical input timestamps across train and test.

### Why require a continuous segment?

The lag operator assumes a known fixed time interval between successive rows. If a missing 15-minute bin is dropped, samples on either side become adjacent in array position even though they are 30 minutes apart. Reindexing and segmenting prevents this false adjacency.

### Why 8 lags?

Eight 15-minute intervals provide two hours of recent history. It is an experiment setting, not a universally optimal physical memory length. It should be selected using prior validation or domain justification, then tested on independent periods.

### Does including CO₂ among the multivariate inputs leak the target?

No, not under the notebook's indexing: input rows are \(t-8\) through \(t-1\), while the target is CO₂ at \(t\). Leakage would occur if the input window included row \(t\), or if preprocessing/scaling/feature selection used future target information.

### Why is persistence a meaningful baseline?

For a smooth series over a short horizon, the latest observed value can be hard to beat. Persistence quantifies the benefit of learning a more complex mapping. It is not a suitable model for every horizon or abrupt-change use case.

### Why can Gradient Boosting beat a single shallow tree?

Each shallow tree corrects part of the errors left by the existing ensemble. Many constrained trees can represent a nonlinear function through additive updates while limiting the instability of a single deep tree. Too many trees, excessive depth, or an overly large learning rate can still overfit.

### Why standardize inputs for tree models?

It is not generally required for axis-aligned decision-tree splits. It was retained for consistency with the recorded pipeline. The important leakage property is that the scaler is fitted on training input only.

### What does a high CO₂ feature importance mean?

Within this fitted boosted model, CO₂ lag features were frequently/usefully selected for splits under the implementation's importance definition. It does not show that CO₂ causes future CO₂, nor that other channels lack physical relevance. Correlated inputs can share or distort importance.

### What is the distinction between rolling and fixed-origin forecasts?

Rolling one-step uses newly observed actual values as each next forecast origin advances. Fixed-origin produces a multi-step path using only information available at the initial origin. Rolling usually has an easier information set for later points; the scores answer different operational questions.

### Why did fixed-origin ARIMA error become much larger?

An AR model's multi-step forecast generally converges toward its long-run mean as the forecast horizon increases. A five-day forecast can therefore flatten and miss changing levels. A rolling one-step forecast repeatedly incorporates the latest actual and can perform much better without implying the same multi-day fixed-origin skill.

### What does ADF's small p-value establish?

It is evidence against the test's unit-root null under the chosen regression/lags. It does not prove full stationarity, absence of seasonality, constant variance, or correct ARIMA specification.

### What do ACF and PACF tell you?

They describe sample dependence across lags and help propose orders. They are diagnostic heuristics affected by finite sample noise, nonstationarity, seasonal structure, and model differencing; model adequacy still requires residual checks and out-of-sample evaluation.

### Why can SARIMAX be worse than ARIMA?

Exogenous predictors may add little incremental signal; collinearity, measurement noise, small samples, model misspecification, or unavailable future covariates can degrade forecasts. Here future temperature/humidity were held constant, which is not the same as knowing their future values.

### Why report both MAE and RMSE?

MAE measures typical absolute error; RMSE emphasizes large errors. Their gap can reveal that a model has occasional large misses. For an air-quality application, spikes may matter disproportionately, so also inspect error timing and operational thresholds.

### Is this evidence that sensor variables other than CO₂ do not matter?

No. The experiment is a predictive ablation for one sensor, one continuous segment, one two-hour lookback, and a 15-minute horizon. It says only that the fitted multivariate model did not materially outperform the CO₂-only model on this split. It is not a causal or cross-site claim.

## 9. What a defensible next experiment would do

1. Freeze one preprocessing definition and verify the resulting timestamp/value series.
2. Choose a common evaluation protocol: rolling one-step or fixed-origin multi-step.
3. Use identical target timestamps and horizons for persistence, ARIMA-family models, and ML models.
4. Tune only on training/validation data; reserve a later test period for final reporting.
5. Save predictions, timestamps, package versions, and model configuration.
6. Report MAE, RMSE, R², prediction overlays, residual diagnostics, and errors around sharp increases.
7. Repeat across additional sensors/sites and time periods before generalizing.
8. If comparing paired errors statistically, use a time-aware uncertainty method such as a moving-block bootstrap rather than resampling individual timestamps as if independent.

## 10. Literature context

The project report lists the following papers as literature context. Their specific findings are not assumed or reproduced in this guide:

- Karmakar, P., Pradhan, S., & Chakraborty, S. (2024). *Indoor air quality dataset with activities of daily living in low to middle-income communities*. NeurIPS 37, 70076–70100.
- Dutta, J., & Roy, S. (2021). “IndoorSense: Context based indoor pollutant prediction using SARIMAX model.” *Multimedia Tools and Applications*, 80, 19989–20018.
- Kallio, J. et al. (2021). “Forecasting office indoor CO₂ concentration using machine learning with a one-year dataset.” *Building and Environment*, 187, 107409.
- Taheri, S., & Razban, A. (2021). “Learning-based CO₂ concentration prediction: Application to indoor air quality control using demand-controlled ventilation.” *Building and Environment*, 205, 108164.
