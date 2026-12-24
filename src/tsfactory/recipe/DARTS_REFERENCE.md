# Darts reference: everything Darts offers, for a YAML-driven forecast.py

**Version: darts 0.48.1** (PyPI `darts`), Python 3.12.
Backends in that venv [I]: torch 2.15.0, pytorch_lightning 2.6.6, lightgbm 4.7.0, catboost 1.2.10, xgboost 3.4.1,
statsforecast 2.0.1, statsmodels 0.15.0, prophet 1.5.0, scikit-learn 1.9.1, **neuralforecast 3.4.0**,
huggingface_hub 2.5.0, **optuna 5.1.0, ray 2.60.1**, tirex-2 0.5.0, tfc-t0 0.6.1. Not installed: `tirex-ts`
→ TiRexModel (v1) is a `NotImportedModule` stub; TiRex2Model and T0Model work.
Weights of Chronos-2, TimesFM-2.5, TimesFM-3, TiRex-2, T0 and PatchTST-FM download to the Hugging Face cache on first use.
Not in Darts, wrapped by kit/foundation_models.py as darts FoundationModels (zero-shot, QuantileRegression over the
model's own levels): Chronos3Model (chronos-forecasting 3.0, P + F, any level), Toto2Model (toto-2 2.0, no covariates,
0.1..0.9), IAmTimeModel (iamtime 0.1.0, P + F, any level), CiProtoModel (continuousintelligence 0.3.0, P + F, 0.1..0.9),
TimestralModel (timestral, P + F, 21 levels as Chronos-2), SimonsModel (simons-forecasting 0.1.4, F only, 0.1..0.9). `hub_model_name` picks another size.

Tags: **[I]** = verified in the installed 0.48.1 (signature, property, source, docstring) or by running it there
(probe: 200 hourly series x ~476 points, a laptop CPU, `accelerator=cpu`; times are relative). **[D]** = docs/docstring text not
executed, backend docs, or the author's judgement. **[0.41]** = measured only on 0.41.0 (same torch/lightgbm versions).

`darts.models.__all__`: 64 names [I]. Forecasters a recipe would use: **53** (table §1). Not forecasters:
GaussianProcessFilter, KalmanFilter, MovingAverageFilter (filters); LightGBM/CatBoost/XGB/SKLearn
ClassifierModel (classification targets); EnsembleModel (abstract); aliases RegressionModel=SKLearnModel,
RandomForest=RandomForestModel.

### What changed 0.41.0 → 0.48.1 [I, by diffing signatures in both venvs]
- **New models**: TimesFM3Model, PatchTSTFMModel, TiRexModel, TiRex2Model, T0Model (foundation);
  NeuralForecastModel (any of 37 NeuralForecast architectures); MultivariateModel (one local model per component).
- **Foundation-model fine-tuning now works**: `enable_finetuning: bool | {"unfreeze": [glob...]} | {"freeze": [glob...]}`
  (in 0.41 it was hard-disabled). The kwarg exists on every torch model (default None).
- **Variable context**: foundation models accept `input_chunk_length=(min, max)` → shorter series are left-padded
  instead of being rejected. Must be a Python tuple (a YAML list is rejected, verified).
- `TimesFM2p5Model(use_longer_projection_head=False)` → True allows ocl+shift ≤ 1024 (else ≤ 128).
  No flip invariance option (Google's timesfm `force_flip_invariance`, default True): the kit's `model.flip` does it (MENU.md).
- `StatsForecastModel(model='AutoARIMA', model_kwargs=None, ...)` — model by **name** (was: instance only).
- `min_train_length=None` added to all local models (ARIMA, ETS, Theta, FFT, Kalman, Prophet, VARIMA, all statsforecast).
- SKLearn-family `fit(..., stride=1)` (subsample training windows; torch had it already).
- All data transformers gain `columns=None` (transform only some components); BaseDataTransformer `uses_insample`.
- Metrics: `crps`, `mcrps` added. Likelihood list unchanged.
- Fixed vs 0.41: `Theta`/`FourTheta` crashed in 0.41 with statsmodels 0.15 (`initialization_method must be a string`);
  they work in 0.48.1 **except FourTheta on float32 series (TypeError)** [I].

---

## 0. The rules a generic forecast.py must obey (all [I] unless marked)

1. **Import order**: `import torch` then fitting LightGBM **segfaults (exit 139)** on macOS (two libomp).
   `import lightgbm` first (or import `darts.models` before torch — Darts imports lightgbm itself) is safe.
   `KMP_DUPLICATE_LIB_OK=TRUE` does not help. A segfault can't be caught by try/except. (Our forecast.py already
   imports lightgbm first.)
2. **No NaN in targets**: sklearn-family (`Input y contains NaN`) and statsforecast (`does not handle missing values`)
   raise; **torch models silently train on NaN** (NHiTS fit succeeded) → garbage without an error. Fill first.
3. **String static covariates crash sklearn-family** → StaticCovariatesTransformer or `use_static_covariates=False`.
   `from_group_dataframe` adds the group id as a (string) static covariate unless `drop_group_cols`.
4. **n > output_chunk_length ⇒ auto-regression ⇒ past covariates must extend n-ocl steps into the future** →
   ValueError. Set `output_chunk_length = horizon` whenever past covariates are used.
5. **Short series**: one series shorter than max lag + ocl in a panel makes the whole sklearn fit fail
   (`do not share any common times`); predicting on a too-short series fails. Filter/fallback in forecast.py.
   Foundation models with `input_chunk_length=(min,max)` avoid this.
6. **Probabilistic torch models with `num_samples=1` return ONE RANDOM SAMPLE**, not the median: two predict calls
   gave different values and differed from q0.5. For a MASE point forecast use `predict_likelihood_parameters=True`
   and take the `_q0.500` column (or num_samples ≥ 200 and median). SKLearn-family with `likelihood='quantile'`
   and num_samples=1 returns the median (source `_get_median_prediction`) — no problem there.
7. **`multi_models=True` (default) for LightGBM/XGB/CatBoost = one booster per horizon step** (x per quantile with
   `likelihood='quantile'`): ocl=24 → 30.8 s vs 0.98 s with `multi_models=False`; 3 quantiles → 63 s.
8. **Local models are per-series**: `fit(list)` raises. NaiveEnsemble/RegressionEnsemble with any local member
   cannot fit a list either.
9. **MPS needs float32**: float64 series on `accelerator=mps` → TypeError (forecast.py casts series to float32).
   forecast.py sets the device from `fit.accelerator` (auto: cuda, else mps, else cpu).
10. **FourTheta fails on float32 series** (our forecast.py casts everything to float32) → cast back to float64 for it.
11. **Tuples**: `input_chunk_length=(min,max)` (foundation) and `lags_future_covariates=(past,future)` need tuples;
    YAML gives lists. Lists for lags are valid but mean explicit lag lists; ARIMA `seasonal_order` list works.

---

## 1. All forecasting models (0.48.1)

L = local (fit one series), G = global (fit list). MV = multivariate target. Cov: P past, F future, S static.
Cost for ~1k series x ~1k points, CPU, one fit+predict: **instant** <1 s, **seconds** <1 min, **minutes**, **slow** >10 min
(extrapolated x~10 from the 200x476 probe [I-measured / D-extrapolated]).

| # | Class | L/G | MV | Cov | Probabilistic | Cost | Key params |
|---|---|---|---|---|---|---|---|
| 1 | NaiveDrift | L | yes | – | no | instant | – |
| 2 | NaiveMean | L | yes | – | no | instant | – |
| 3 | NaiveMovingAverage | L | yes | – | no | instant | input_chunk_length=1 |
| 4 | NaiveSeasonal | L | yes | – | no | instant | K=1 (set season) |
| 5 | GlobalNaiveAggregate | G | yes | – | no | instant | icl, ocl, agg_fn='mean' |
| 6 | GlobalNaiveDrift | G | yes | – | no | instant | icl, ocl |
| 7 | GlobalNaiveSeasonal | G | yes | – | no | instant | icl (=season), ocl |
| 8 | ExponentialSmoothing (statsmodels) | L | no | – | samples | seconds | trend, damped, seasonal, seasonal_periods, error |
| 9 | Theta | L | no | – | no | instant | theta=2, seasonality_period, season_mode |
| 10 | FourTheta | L | no | – | no | instant | theta, seasonality_period, season_mode, model_mode, trend_mode, normalization |
| 11 | FFT | L | no | – | no | instant | nr_freqs_to_keep, required_matches, trend, trend_poly_degree |
| 12 | ARIMA (statsmodels) | L | no | F | samples | seconds–minutes | p,d,q, seasonal_order, trend |
| 13 | VARIMA | L | yes (≥2) | F | samples | slow | p,d,q,trend |
| 14 | KalmanForecaster | L | yes | F | samples | seconds | dim_x |
| 15 | Prophet | L | no | F | samples | minutes (~0.15 s/series) | add_seasonalities, country_holidays, **prophet_kwargs |
| 16 | AutoARIMA (sf) | L | no | F | quantiles/samples | **slow** (~24 s/series at season 24) | season_length + sf kwargs |
| 17 | AutoETS (sf) | L | no | F | quantiles/samples | minutes (~0.2 s/series) | season_length, model='ZZZ', damped |
| 18 | AutoCES (sf) | L | no | F | quantiles/samples | minutes | season_length, model='Z' |
| 19 | AutoTheta (sf) | L | no | F | quantiles/samples | seconds–minutes (~0.05–0.1 s/series) | season_length, decomposition_type, model |
| 20 | AutoMFLES (sf) | L | no | F | via prediction_intervals | minutes | **test_size required**, season_length, n_windows, metric |
| 21 | AutoTBATS (sf) | L | no | F | quantiles/samples | slow | **season_length required** |
| 22 | TBATS (sf) | L | no | F | quantiles/samples | slow | **season_length required** |
| 23 | Croston (sf) | L | no | F | via prediction_intervals | instant | version ∈ classic/optimized/sba/tsb |
| 24 | StatsForecastModel | L | no | F | model-dependent | model-dependent | model='<any statsforecast class name>', model_kwargs |
| 25 | MultivariateModel | L | yes (wrap) | as base | as base | n_components x base | model='<darts model name>', model_kwargs |
| 26 | LinearRegressionModel | G | yes | P F S | quantile (QuantileRegressor, slow), poisson | instant | lags*, ocl, multi_models, sklearn kwargs |
| 27 | LightGBMModel | G | yes | P F S + categorical | quantile, poisson | seconds (multi_models=False) / minutes (True) | lags*, ocl, multi_models, categorical_*, LGBM kwargs |
| 28 | XGBModel | G | yes | P F S | quantile, poisson | minutes | lags*, ocl, multi_models, XGB kwargs |
| 29 | CatBoostModel | G | yes | P F S + categorical | quantile, poisson, gaussian | minutes | lags*, ocl, multi_models, categorical_*, CatBoost kwargs |
| 30 | RandomForestModel | G | yes | P F S | no | minutes | lags*, n_estimators, max_depth |
| 31 | SKLearnModel | G | yes | P F S | no | estimator-dependent | model=<sklearn estimator instance> |
| 32 | NBEATSModel | G | yes | P | likelihood | slow (74 s/epoch at 200x476) | generic_architecture, num_stacks=30, ... |
| 33 | NHiTSModel | G | yes | P | likelihood | minutes (9 s/epoch) | num_stacks=3, layer_widths=512, pooling_kernel_sizes, n_freq_downsample |
| 34 | TiDEModel | G | yes | P F S | likelihood | seconds–minutes (3 s/epoch) | hidden_size=128, encoder/decoder layers, temporal_* |
| 35 | TSMixerModel | G | yes | P F S | likelihood | minutes (15 s/epoch) | hidden_size, ff_size, num_blocks |
| 36 | TFTModel | G | yes | P F S | likelihood (QuantileRegression default) | slow (34 s/epoch) | hidden_size=16, lstm_layers, heads, add_relative_index |
| 37 | DLinearModel | G | yes | P F S | likelihood | seconds (2 s/epoch) | kernel_size=25, shared_weights |
| 38 | NLinearModel | G | yes | P F S | likelihood | seconds (2 s/epoch) | shared_weights, normalize=True |
| 39 | TCNModel | G | yes | P | likelihood | minutes (20 s/epoch) | kernel_size, num_filters, dilation_base |
| 40 | TransformerModel | G | yes | P | likelihood | slow (87 s/epoch) | d_model, nhead, layers |
| 41 | BlockRNNModel | G | yes | P F(as past) S | likelihood | minutes (9 s/epoch) | model ∈ RNN/LSTM/GRU, hidden_dim |
| 42 | RNNModel | G | yes | F | likelihood | minutes (13 s/epoch) | model, hidden_dim, training_length (ocl=1) |
| 43 | NeuralForecastModel | G | yes | per base model (hist/futr/stat exog) | likelihood | base-dependent | model='<NF name>', model_kwargs |
| 44 | Chronos2Model | G zero-shot (+FT) | yes, joint | P F | QuantileRegression ⊂ 21 quantiles | see §8 | hub_model_name, icl ≤ 8192, ocl+shift ≤ 1024 |
| 45 | TimesFM2p5Model | G zero-shot (+FT) | per-component | – | QR ⊂ 0.1..0.9 | see §8 | use_longer_projection_head, icl+ocl+shift ≤ 16384 |
| 46 | TimesFM3Model | G zero-shot (+FT) | yes, joint (≤32 channels) | P F | QR ⊂ 0.1..0.9 | not measured (not cached) | **accept_license=True** (non-commercial), icl ≤ 15360 |
| 47 | PatchTSTFMModel | G zero-shot (+FT) | per-component | – | QR ⊂ 0.01..0.99 | not measured | icl+ocl+shift ≤ 8192 |
| 48 | TiRexModel | G zero-shot (+partial FT) | per-component | – | QR ⊂ 0.1..0.9 | **needs tirex-ts** | accept_license=True, ocl+shift ≤ 2048, setup_kwargs |
| 49 | TiRex2Model | G zero-shot (+FT) | yes, joint | P F | QR ⊂ 0.1..0.9 | installed | ocl+shift ≤ 320, setup_kwargs, inference_kwargs |
| 50 | T0Model | G zero-shot (+FT) | yes | P F | QR | installed | hub t0-alpha/beta/gamma |
| 51 | NaiveEnsembleModel | G | yes | union | if all members prob. | sum | forecasting_models (global only for lists) |
| 52 | RegressionEnsembleModel | G | yes | union | if regressor prob. | sum + regressor | forecasting_models, regression_train_n_points, regression_model |
| 53 | ConformalNaiveModel / ConformalQRModel | G wrapper | yes | as wrapped | conformal quantiles | wrapped x calibration | model (**pre-fitted**), quantiles, cal_length |

Capability flags verified by instantiating and reading `supports_*` properties [I, 0.41; signatures re-diffed in
0.48]. Notes:
- SKLearn-family covariate flags are dynamic: True only when `lags_past_covariates` / `lags_future_covariates` set.
- statsforecast/statsmodels/Prophet/Kalman/ARIMA: future covariates only. When the base model has no native exog,
  Darts regresses the target on future covariates (LinearRegression) and fits the stat model on residuals; future
  covariates are unsupported if the series has NaN [I docstring].
- Transferable local models (ARIMA, VARIMA, Kalman, statsforecast) can `predict(n, series=new)`; others cannot.
- Only global models accept `sample_weight`.

---

## 2. Constructor parameters (0.48.1, exact) [I]

### 2.1 Baselines
`NaiveDrift()`, `NaiveMean()`, `NaiveMovingAverage(input_chunk_length=1)`, `NaiveSeasonal(K=1)`;
`GlobalNaiveAggregate(input_chunk_length, output_chunk_length, output_chunk_shift=0, agg_fn='mean', **torch_kwargs)`
(agg_fn: torch reduction name e.g. mean/median/sum/max/min, or callable); `GlobalNaiveDrift(icl, ocl, shift=0)`,
`GlobalNaiveSeasonal(icl, ocl, shift=0)` — torch-based, no trainable weights.

### 2.2 Classical (statsmodels / Darts / Prophet) — all gained `min_train_length=None`
- `ExponentialSmoothing(trend=ModelMode.ADDITIVE, damped=False, seasonal=SeasonalityMode.ADDITIVE, seasonal_periods=None, error='add', random_errors=None, random_state=None, min_train_length=None, kwargs=None, **fit_kwargs)`;
  ModelMode/SeasonalityMode ∈ {ADDITIVE, MULTIPLICATIVE, NONE} (`darts.utils.utils`, enums — YAML needs a name→enum map).
- `Theta(theta=2, seasonality_period=None, season_mode=MULTIPLICATIVE, min_train_length=None)` — multiplicative needs >0 data.
- `FourTheta(theta=2, seasonality_period=None, season_mode=MULTIPLICATIVE, model_mode=ModelMode.ADDITIVE, trend_mode=TrendMode.LINEAR, normalization=True, min_train_length=None)`; TrendMode ∈ {LINEAR, EXPONENTIAL}. float64 only.
- `FFT(nr_freqs_to_keep=10, required_matches=None, trend=None, trend_poly_degree=3, min_train_length=None)`; trend ∈ {None,'poly','exp'} [D].
- `ARIMA(p=12, d=1, q=0, seasonal_order=(0,0,0,0), trend=None, random_state=None, add_encoders=None, min_train_length=None)`; p/q int or lag list; trend ∈ n/c/t/ct.
- `VARIMA(p=1, d=0, q=0, trend=None, add_encoders=None, random_state=None, min_train_length=None)`.
- `KalmanForecaster(dim_x=1, kf=None, add_encoders=None, random_state=None, min_train_length=None)`.
- `Prophet(add_seasonalities=None, add_regressor_configs=None, country_holidays=None, cap=None, floor=None, add_encoders=None, random_state=None, suppress_stdout_stderror=True, min_train_length=None, **prophet_kwargs)`;
  add_seasonalities = dict/list `{name, seasonal_periods, fourier_order, prior_scale?, mode?}`; country_holidays ISO code.

### 2.3 statsforecast-backed (statsforecast 2.0.1)
Darts wrapper signature: `(*args, add_encoders=None, quantiles=None, random_state=None, min_train_length=None, **kwargs)`;
args/kwargs → statsforecast class verbatim. `quantiles` = levels returned with `predict_likelihood_parameters=True`.
Statsforecast params [I, introspected in 0.41 venv with statsforecast 2.1.1 — 2.0.1 may lack newest args, D]:
- AutoARIMA: `d, D, max_p=5, max_q=5, max_P=2, max_Q=2, max_order=5, max_d=2, max_D=1, start_p=2, start_q=2, start_P=1, start_Q=1, stationary=False, seasonal=True, ic='aicc', stepwise=True, nmodels=94, trace, approximation=False, method, truncate, test='kpss', test_kwargs, seasonal_test='seas', seasonal_test_kwargs, allowdrift=True, allowmean=True, blambda, biasadj, season_length=1, prediction_intervals`.
- AutoETS: `season_length=1, model='ZZZ' (E/T/S each Z,A,M,N), damped=None, phi=None, prediction_intervals`.
- AutoCES: `season_length=1, model='Z' (Z,N,S,P,F)`.  AutoTheta: `season_length=1, decomposition_type='multiplicative'|'additive', model=None|'STM'|'OTM'|'DSTM'|'DOTM'`.
- AutoMFLES: `test_size (required), season_length=None (int|list), n_windows=2, config=None, step_size=None, metric='smape'`.
- AutoTBATS: `season_length (required, int|list), use_boxcox=None, bc_lower_bound=0, bc_upper_bound=1, use_trend=None, use_damped_trend=None, use_arma_errors=True`. TBATS: same, defaults `use_boxcox=True, use_trend=True, use_damped_trend=False, use_arma_errors=False`.
- Croston: `version='classic'|'optimized'|'sba'|'tsb', alpha_d, alpha_p` (tsb only).
- **StatsForecastModel(model='AutoARIMA', model_kwargs=None, add_encoders, quantiles, random_state, min_train_length)**: any `statsforecast.models` class by name — e.g. MSTL, SeasonalNaive, HistoricAverage, WindowAverage, SeasonalWindowAverage, ADIDA, IMAPA, TSB, DynamicOptimizedTheta, AutoRegressive, GARCH, ARCH, Holt, HoltWinters, SimpleExponentialSmoothingOptimized [D for the list; I for the mechanism: `StatsForecastModel(model="AutoETS"/"SeasonalNaive", model_kwargs={season_length:24})` ran].
- `prediction_intervals=ConformalIntervals(h, n_windows)` (statsforecast.utils) — object, needed for MFLES/Croston/MSTL quantiles.

### 2.4 MultivariateModel (new)
`MultivariateModel(model, model_kwargs=None)`: model = darts model name/class/instance; one copy per target
component (no cross-component interaction); bypassed if the base already supports multivariate. Makes univariate
local models usable on `joint_targets` series [I].

### 2.5 SKLearn ("regression") family
```
lags=None, lags_past_covariates=None, lags_future_covariates=None, output_chunk_length=1, output_chunk_shift=0,
add_encoders=None, likelihood=None, quantiles=None, random_state=None, multi_models=True, use_static_covariates=True,
[categorical_past_covariates, categorical_future_covariates, categorical_static_covariates]  # LGBM, CatBoost only
**kwargs  # -> estimator constructor
```
- At least one lags arg required. `lags`: int n → [-1..-n]; list of negative ints; dict `{component: int|list, 'default_lags': ...}`.
  `lags_past_covariates`: same. `lags_future_covariates`: tuple (past, future) → [-past..future-1] | list of ints (≤0 and >0 allowed) | dict.
- ocl: steps per call; n ≤ ocl one-shot, n > ocl autoregressive. `output_chunk_shift` > 0 forbids autoregression.
- `multi_models`: True = one estimator per step; False = single estimator with shifted lags (≈30x faster at ocl 24). Forced True if ocl=1.
- Lag l of `lags_future_covariates` is read relative to the chunk's first step (multi_models True) or to the day ocl-1
  steps before the step (False): darts' [0] with ocl 28 and multi_models False reads the date 27 days early. The kit
  (forecast.py known_lags) treats a recipe's list as days around each step's own day and gives darts
  range(min, ocl + max) (MENU.md).
- `use_static_covariates`: numeric, same width across series. `categorical_*`: integer-encoded component names (LGBM/CatBoost).
- `likelihood`: Linear {quantile → sklearn QuantileRegressor, poisson → PoissonRegressor}; LightGBM {quantile, poisson} (sets `objective`);
  XGB {quantile → `reg:quantileerror`, poisson → `count:poisson`}; CatBoost {quantile → `Quantile:alpha=q`, poisson, gaussian → `RMSEWithUncertainty`};
  RandomForest/SKLearnModel: none. One model per quantile. Set `quantiles` explicitly (include 0.5).
- Estimator defaults [I]: LGBMRegressor (n_estimators=100, learning_rate=0.1, num_leaves=31, max_depth=-1, min_child_samples=20, subsample=1, colsample_bytree=1, reg_alpha=0, reg_lambda=0, objective=None→l2);
  CatBoostRegressor {loss_function='RMSE', allow_writing_files=False}; XGBRegressor {objective='reg:squarederror', enable_categorical=True}; LinearRegression {fit_intercept=True, positive=False}.
- Deterministic objectives via kwargs [D, backend docs]: LGBM `objective` ∈ regression/l2, regression_l1/l1, huber, fair, poisson, quantile(+alpha), mape, gamma, tweedie;
  XGB `objective` ∈ reg:squarederror, reg:absoluteerror, reg:pseudohubererror, reg:tweedie, count:poisson, reg:gamma; CatBoost `loss_function` ∈ RMSE, MAE, Quantile:alpha=0.5, MAPE, Poisson, Tweedie:variance_power=x, Huber:delta=x, MultiRMSE (native multi-output).
  For MASE (median-optimal) l1/MAE or quantile 0.5 is the natural default [D].
- `RandomForestModel(lags…, n_estimators=100, max_depth=None, …, **sklearn RF kwargs)`; `SKLearnModel(lags…, model=<estimator instance>)` (non-multioutput estimators wrapped in MultiOutputRegressor).
- `fit(series, past_covariates, future_covariates, val_series, val_past_covariates, val_future_covariates, max_samples_per_ts=None, n_jobs_multioutput_wrapper=None, sample_weight=None, val_sample_weight=None, stride=1, verbose=None, **kwargs→estimator.fit)`.
  `val_series` → eval_set; early stopping via estimator kwargs (LGBM fit `callbacks=[lightgbm.early_stopping(k)]`, XGB/CatBoost ctor `early_stopping_rounds`) [D].

### 2.6 Torch models — shared
`TorchForecastingModel.__init__`: `batch_size=32, n_epochs=100, model_name=None, work_dir=<cwd>, log_tensorboard=False, nr_epochs_val_period=1, force_reset=False, save_checkpoints=False, add_encoders=None, random_state=None, pl_trainer_kwargs=None, show_warnings=False, enable_finetuning=None`.
`PLForecastingModule` kwargs: `loss_fn=MSELoss(), torch_metrics=None, likelihood=None, optimizer_cls=torch.optim.Adam, optimizer_kwargs=None, lr_scheduler_cls=None, lr_scheduler_kwargs=None, use_reversible_instance_norm=False` (bool or dict e.g. {affine: …} in 0.48 [I source]).
- `loss_fn`: torch.nn loss instance (MSELoss, L1Loss, HuberLoss(delta), SmoothL1Loss…) or darts.utils.losses {MAELoss, MapeLoss, SmapeLoss}; ignored if likelihood set.
- `likelihood` (darts.utils.likelihood_models): QuantileRegression(quantiles=None), GaussianLikelihood(prior_mu, prior_sigma, prior_strength=1, beta_nll=0), Laplace, Poisson, NegativeBinomial(), Gamma, LogNormal, Cauchy, Gumbel, HalfNormal, Exponential, Weibull, Beta, Bernoulli, ContinuousBernoulli, Geometric, Dirichlet.
- `optimizer_cls`: a **class** from torch.optim (AdamW, SGD, RMSprop…) + `optimizer_kwargs` {lr, weight_decay}; `lr_scheduler_cls`: a class from torch.optim.lr_scheduler (+kwargs; ReduceLROnPlateau needs `monitor`). Verified: passing classes works.
- `pl_trainer_kwargs`: accelerator (cpu|mps), devices, enable_progress_bar, enable_model_summary, logger, gradient_clip_val, precision, max_time, callbacks=[EarlyStopping(monitor='val_loss'|'train_loss', patience, min_delta, mode)].
- fit: `series, past_covariates, future_covariates, val_series, val_past_covariates, val_future_covariates, trainer=None, verbose=None, epochs=0, max_samples_per_ts=None, dataloader_kwargs=None, sample_weight=None, val_sample_weight=None, stride=1, load_best=False`.
- predict: `n, series, past_covariates, future_covariates, trainer, batch_size, verbose, n_jobs=1, roll_size, num_samples=1, dataloader_kwargs, mc_dropout=False, predict_likelihood_parameters=False, show_warnings=True, random_state`.

### 2.7 Torch models — specific (unchanged from 0.41)
- NBEATS: `generic_architecture=True, num_stacks=30, num_blocks=1, num_layers=4, layer_widths=256, expansion_coefficient_dim=5, trend_polynomial_degree=2, dropout=0.0, activation='ReLU'`.
- NHiTS: `num_stacks=3, num_blocks=1, num_layers=2, layer_widths=512, pooling_kernel_sizes=None, n_freq_downsample=None, dropout=0.1, activation='ReLU', MaxPool1d=True` (activation ∈ ReLU, RReLU, PReLU, ELU, Softplus, Tanh, SELU, LeakyReLU, Sigmoid, GELU [D]).
- TiDE: `num_encoder_layers=1, num_decoder_layers=1, decoder_output_dim=16, hidden_size=128, temporal_width_past=4, temporal_width_future=4, temporal_hidden_size_past=None, temporal_hidden_size_future=None, temporal_decoder_hidden=32, use_layer_norm=False, dropout=0.1, use_static_covariates=True`.
- TSMixer: `hidden_size=64, ff_size=64, num_blocks=2, activation='ReLU', dropout=0.1, norm_type='LayerNorm', normalize_before=False, use_static_covariates=True`.
- TFT: `hidden_size=16, lstm_layers=1, num_attention_heads=4, full_attention=False, feed_forward='GatedResidualNetwork', dropout=0.1, hidden_continuous_size=8, categorical_embedding_sizes=None, add_relative_index=False, skip_interpolation=False, loss_fn=None, likelihood=None, norm_type='LayerNorm', use_static_covariates=True` — needs future covariates or `add_relative_index=True` (verified error otherwise).
- DLinear: `shared_weights=False, kernel_size=25, const_init=True, use_static_covariates=True`. NLinear: `shared_weights=False, const_init=True, normalize=True, use_static_covariates=True`.
- TCN: `kernel_size=3, num_filters=3, num_layers=None, dilation_base=2, weight_norm=False, dropout=0.2`.
- Transformer: `d_model=64, nhead=4, num_encoder_layers=3, num_decoder_layers=3, dim_feedforward=512, dropout=0.1, activation='relu', norm_type=None, custom_encoder=None, custom_decoder=None`.
- BlockRNN: `model='RNN'|'LSTM'|'GRU', hidden_dim=25, n_rnn_layers=1, hidden_fc_sizes=None, dropout=0.0, activation='ReLU', use_static_covariates=True`. RNNModel: `input_chunk_length, model, hidden_dim=25, n_rnn_layers=1, dropout=0.0, training_length=24` (ocl=1).

### 2.8 NeuralForecastModel (new)
`NeuralForecastModel(input_chunk_length, output_chunk_length, output_chunk_shift=0, model='TiDE', model_kwargs=None, use_static_covariates=True, **torch_kwargs)`.
`model` ∈ neuralforecast 3.4.0 models [I]: RNN, GRU, LSTM, TCN, DeepAR, DilatedRNN, MLP, NHITS, NBEATS, NBEATSx, DLinear,
NLinear, TFT, VanillaTransformer, Informer, Autoformer, PatchTST, FEDformer, StemGNN, HINT, TimesNet, TimeLLM, TSMixer,
TSMixerx, MLPMultivariate, iTransformer, BiTCN, TiDE, DeepNPTS, SOFTS, SOFTSSharp, TimeMixer, KAN, RMoK, TimeXer, xLSTM, XLinear.
`model_kwargs` = architecture only; `input_size`, `h`, `n_series`, exog lists, `loss`, `learning_rate`, `max_steps` are
set by Darts (use Darts loss_fn/likelihood/optimizer/n_epochs). Covariates only if the NF base supports
hist/futr/stat exog. Univariate bases fold components into the batch [I docstring]. New capability: PatchTST,
iTransformer, TimeMixer, KAN, xLSTM, BiTCN, NBEATSx, TimeXer — not in Darts natively.

### 2.9 Foundation models (0.48.1) [I signatures; I/D docstrings]
Common: `input_chunk_length: int | (min,max) tuple, output_chunk_length, output_chunk_shift=0, likelihood=None | QuantileRegression(subset), hub_model_name, hub_model_revision, local_dir, **torch_kwargs` (+ `enable_finetuning`, `n_epochs`, optimizer… used only when fine-tuning).
`fit()` is mandatory even zero-shot (no weight update unless enable_finetuning). likelihood=None → deterministic median.
Fine-tuning loss always uses all pre-trained quantiles. `use_reversible_instance_norm` ignored where model has its own.

| Model | Default hub id (alternatives) | Params | Size | Covariates | Limits | Quantiles | License | Extra pkg |
|---|---|---|---|---|---|---|---|---|
| Chronos2Model | amazon/chronos-2 (autogluon/chronos-2-small 28M, autogluon/chronos-2-synth) | – | 120M | P + F, joint multivariate (group attention) | icl ≤ 8192; ocl+shift ≤ 1024 | 0.01,0.05,0.1…0.95,0.99 | Apache-2.0 | none (cached) |
| TimesFM2p5Model | google/timesfm-2.5-200m-pytorch @1d95242 | use_longer_projection_head=False | 200M | none (per component) | icl+ocl+shift ≤ 16384; ocl+shift ≤ 128 (≤1024 with longer head) | 0.1…0.9 | Apache-2.0 | none (cached) |
| TimesFM3Model | google/timesfm-3.0-pytorch | **accept_license=True required** | – | P + F, joint, ≤32 channels total | icl ≤ 15360 | 0.1…0.9 | weights: TimesFM Non-Commercial License v1 | none (download) |
| PatchTSTFMModel | ibm-granite/granite-timeseries-patchtst-fm-r1 @151f9c6 (ibm-research/patchtst-fm-r1 non-commercial) | – | 260M | none (per component) | icl+ocl+shift ≤ 8192 | 0.01…0.99 | Apache-2.0 | none (download) |
| TiRexModel | NX-AI/TiRex | accept_license=True, setup_kwargs (`{"backend": "torch"}` for FT) | – | none | ocl+shift ≤ 2048 | 0.1…0.9 | NXAI Community License | tirex-ts (MISSING) |
| TiRex2Model | NX-AI/TiRex-2 | setup_kwargs, inference_kwargs (e.g. tta_diff) | – | P + F, joint | ocl+shift ≤ 320 | 0.1…0.9 | Apache-2.0 | tirex-2 (installed) |
| T0Model | theforecastingcompany/t0-gamma (t0-alpha, t0-beta 100M) | – | 256M | P (forecast jointly, dropped) + F | – | QR | see model card | tfc-t0 (installed) |

Fine-tuning options: `enable_finetuning=True` (full) or `{"unfreeze": ["*.stack.11.*", "*.output_patch_embedding.*"]}`
(TiRex-2 example for small data) / `{"freeze": [...]}`; TiRex v1: partial only, needs `setup_kwargs={"backend":"torch"}`.
CPU cost of fine-tuning: one 100–260M-param forward+backward per batch — expect minutes per epoch on 1k series [D].

### 2.10 Ensembles and conformal
- `NaiveEnsembleModel(forecasting_models, train_forecasting_models=True, show_warnings=True)` — mean of members.
- `RegressionEnsembleModel(forecasting_models, regression_train_n_points, regression_model=None (→ LinearRegressionModel(fit_intercept=False)), regression_train_num_samples=1, regression_train_samples_reduction='median', train_forecasting_models=True, train_using_historical_forecasts=False, show_warnings=True)`.
  Both fail on a list of series if any member is local (verified); fine with global members (verified).
- `ConformalNaiveModel / ConformalQRModel(model, quantiles, symmetric=True, cal_length=None, cal_stride=1, cal_num_samples=500, random_state=None)` — `model` must be already fitted (ctor raises). Calibrates on historical forecasts of the series passed to predict. Worked on equal-length series in 0.48.1; failed on a panel with different start dates in 0.41 (`inhomogeneous shape`) — re-test before relying on it. Point forecast unchanged → no MASE value.

---

## 3. Feature engineering without custom code

### 3.1 Lags — §2.5. Torch models use contiguous windows (`input_chunk_length`), no lag lists.

### 3.2 add_encoders (any model with covariates; local models: future only) [I]
```yaml
add_encoders:
  cyclic:             {past: [...], future: [...]}   # sin/cos pairs
  datetime_attribute: {past: [...], future: [...]}   # raw integer attribute
  position:           {past: [relative], future: [relative]}   # only 'relative'
  custom:             {past: [callable], future: [callable]}   # callables: not YAML-able
  transformer: Scaler()       # any FittableDataTransformer, fitted on train
  tz: 'CET'
```
Cyclic attributes: month, day, weekday, dayofweek, day_of_week, hour, minute, second, microsecond, nanosecond,
quarter, dayofyear, day_of_year, week, weekofyear, week_of_year. datetime_attribute: any pd.DatetimeIndex attribute.
For sklearn models encoders become features only if the matching lags are set. Encoders extend into the horizon
automatically. No holiday encoder (only Prophet `country_holidays`).

### 3.3 Data transformers (`darts.dataprocessing.transformers`, all gained `columns=None` in 0.48) [I]
- `Scaler(scaler=None→MinMaxScaler, global_fit=False, n_jobs=1, columns=None)` — any sklearn scaler instance.
- `BoxCox(lmbda=None, optim_method='mle'|'pearsonr', global_fit=False)` — positive data.
- `Diff(lags=1|list, dropna=True)` — invertible only with the training tail (not on a stand-alone forecast).
- `Mapper(fn)`, `InvertibleMapper(fn, inverse_fn)`.
- `MissingValuesFiller(fill='auto'(interpolate)|float)`; `darts.utils.missing_values.fill_missing_values(series, fill, **interpolate_kwargs)`.
- `StaticCovariatesTransformer(transformer_num=None→MinMaxScaler, transformer_cat=None→OrdinalEncoder, cols_num, cols_cat)`.
- `WindowTransformer(transforms, treat_na=None|'dropna'|'bfill'|float, forecasting_safe=True, keep_non_transformed=False, include_current=True, keep_names=False)`;
  transform dict `{function: mean|std|min|max|sum|median|var|…, mode: rolling|expanding|ewm, window, min_periods, win_type, center(forced False), closed, components, function_name, + mode kwargs (span/alpha…)}`; same spec in `TimeSeries.window_transform`.
- `MIDAS(low_freq, strip=True, drop_static_covariates=False)`; reconciliators BottomUp/TopDown/MinT (hierarchies only).
- `darts.dataprocessing.Pipeline([...])` chaining [D].

### 3.4 Static covariates
`TimeSeries.from_group_dataframe(df, group_cols, time_col, value_cols, static_cols, metadata_cols, fill_missing_dates=False, freq=None, fillna_value=None, drop_group_cols=None, n_jobs=1)`.
Used by sklearn family, TiDE, TSMixer, TFT, DLinear, NLinear, BlockRNN, NeuralForecast (if base supports stat exog). Not by NBEATS/NHiTS/TCN/Transformer/RNN, foundation models, local models.

---

## 4. Training strategies
- Global panel fit (lists, aligned covariates; different start dates fine — sliced by time) vs local loop (joblib).
- Multivariate target (joint) for global models, TimesFM3/Chronos-2/TiRex-2 joint; MultivariateModel for local.
- `sample_weight`: series/list or `'linear'`|`'exponential'` decay (global only).
- `max_samples_per_ts` (most-recent windows per series) and `stride` on fit (both sklearn and torch in 0.48): main speed knobs for long hourly series (TiDE 1 epoch 3.3 s → 0.43 s with max_samples_per_ts=50) [0.41].
- Validation/early stopping: torch `val_series` + EarlyStopping(`val_loss`), `nr_epochs_val_period`, `load_best` (needs save_checkpoints). Boosters: eval_set + early_stopping kwargs.
- `historical_forecasts(retrain=True|False|int|callable, train_length, val_length)`.
- Foundation models: zero-shot (fit = no-op) or fine-tune (`enable_finetuning`).

## 5. Built-in HPO and evaluation
- `gridsearch(parameters, series, past_covariates, future_covariates, forecast_horizon, stride=1, start, start_format='value', last_points_only=False, show_warnings=True, val_series, use_fitted_values=False, metric=mape, reduction=np.nanmean, verbose=False, n_jobs=1, n_random_samples=None, data_transformers, fit_kwargs, predict_kwargs, sample_weight, random_state)` → (model, params, score).
  Modes: expanding (forecast_horizon), split (val_series), fitted values. `n_random_samples` = random search.
  **Single TimeSeries only** (list → TypeError, verified) → not for panels.
- Optuna 5.1.0 and Ray 2.60.1 are installed in 0.48 venv (docs' recommended HPO), but need code (objective fn) — not YAML.
- `historical_forecasts(...)` fast vectorised path only when `enable_optimization=True`, model global, `retrain=False` (LGBM: 50 series x windows in 0.28 s).
- Metrics: ae, ape, arre, ase, autc, coefficient_of_variation, **crps, mcrps (new)**, dtw_metric, err, mae, mape, wmape, marre, **mase(actual, pred, insample, m=1, …)**, merr, mql, mse, msse, ope, ql, qr, r2_score, rmse, rmsle, rmsse, sape, se, sle, smape, sse, iw, miw, iws, miws, ic, mic, incs_qr, mincs_qr.
- `darts.utils.statistics`: check_seasonality, acf/pacf, stationarity tests, extract_trend_and_seasonality.

## 6. Determinism
- `random_state` on every ctor; `predict(random_state=)` for sampling.
- LightGBM with random_state: identical across fits [I]. Torch CPU with random_state: identical NLinear predictions across fits [I, 0.41].
- Probabilistic torch predict with num_samples=1 is random per call (§0.6) — set `predict(random_state=…)` or use quantile parameters.
- XGB/CatBoost: random_state → seed [D]; MPS kernels may be non-deterministic [D]; statsforecast/statsmodels fits deterministic; Prophet MAP deterministic.

## 7. Gotchas (beyond §0)
1. Frequency: missing timestamps without `fill_missing_dates=True, freq=…` → "could not infer freq" error (verified); with it → NaN rows to fill. pandas aliases `h`, `min`, `ME`, `MS`.
2. Static covariates must have identical columns across series.
3. Covariate spans: past covs `[t - max_past_lag, t + max(0, n-ocl) - 1]`; future covs `[t - past_lags, t + max(n, ocl) + future_lags - 1]`.
4. TFT needs a future input; RNNModel only future covariates; NBEATS/NHiTS/TCN/Transformer only past.
5. AutoMFLES `test_size`, AutoTBATS/TBATS `season_length` are required.
6. Multiplicative seasonality, BoxCox, Poisson/Gamma likelihoods need positive data.
7. Torch default `work_dir` = cwd → `darts_logs/`; set logger False / enable_checkpointing False.
8. Foundation: first construction downloads config+weights from HF (offline: set HF_HUB_OFFLINE=1 with cache); TimesFM3 / TiRex need `accept_license=True`; TimesFM3 & ibm-research PatchTST-FM weights are non-commercial.
9. Numba JIT: first statsforecast call per process is slow (AutoCES 11 s for 5 series in a fresh process).

## 8. Probe timings (200 hourly series x 476 points, ocl=24, a laptop CPU; compare them with each other only)
All measured in 0.48.1 unless marked [0.41]. Multiply by ~10 for 1k series x 1k points (linear in rows) [D].

| What | Time | Note |
|---|---|---|
| LinearRegression fit (lags 48, ocl 24) | 0.07 s | |
| LightGBM fit, lags 48 + past 24 + future (24,24), multi_models=True | 30.8 s | 24 boosters |
| LightGBM same, multi_models=False | 0.98 s | |
| LightGBM likelihood=quantile x3, multi_models=True | 63 s | 72 boosters |
| LightGBM fit stride=4, multi_models=False | 0.45 s | new fit arg |
| CatBoost 100 it / XGB 100 trees / RF 50 trees (50 series), multi_models=True | 9.6 / 11.3 / 5.1 s [0.41] | |
| LightGBM + add_encoders (cyclic hour/dow + month) | 8.8 s | |
| AutoETS (season 24) | ~0.2 s/series (first call incl. numba JIT) | |
| AutoTheta | ~0.1 s/series | |
| AutoARIMA (season 24) | **~24 s/series** | 1k series ≈ 7 h on 1 core |
| AutoCES / AutoMFLES / Croston | 2.3 / 0.35 / 0.03 s per series (fresh process, JIT) | |
| AutoTBATS (season 24) | 0.4 s/series [0.41] | |
| Theta / FourTheta / FFT | <0.005 s/series | |
| ExponentialSmoothing (statsmodels) / ARIMA(12,1,0) / Kalman(dim 4) | 0.1 / 0.14 / 0.04 s/series | |
| Prophet | 0.15 s/series [0.41] | |
| Torch 1 epoch (batch 32): NLinear 2.2, DLinear 2.0, TiDE 3.4, BlockRNN 8.4, NHiTS 9.3 [0.41], RNN 11.6, TCN 14.2, TSMixer 15.8, TFT 35.1, NBEATS 74 [0.41], Transformer 87 [0.41] s | | ~20k windows/epoch |
| TiDE 1 epoch with max_samples_per_ts=50 | 0.41 s | 8x faster |
| TiDE on MPS (float32) | 6.2 s vs 3.4 s CPU | MPS not worth it for small models |
| NeuralForecastModel 1 epoch: PatchTST 19.1 s, KAN 9.5 s | | |
| **Chronos2Model zero-shot, icl 256, fit+predict 200 series** | **1.2 s** | icl 512: 4.5 s predict |
| Chronos2 historical_forecasts 50 series x 4 windows (retrain=False) | 1.1 s | |
| Chronos2 full fine-tune, 1 epoch, 1000 windows | 16.7 s | ≈ 60 windows/s on CPU |
| **TimesFM2p5 zero-shot, icl 256, fit+predict 200 series** | **0.9 s** | icl (24,512): 4.1 s |
| Fixed int icl > series length (TimesFM icl 512 on 476 points) | FAIL | "too short to extract even a single sample" — use (min,max) |
| Chronos2 icl=(24,512) on a 30-point series | 0.3 s, works | |
| Probabilistic torch, num_samples=1 | random draw | see §0.6 |
| gridsearch on list of series | FAIL | single series only |
| LGBM historical_forecasts 50 series, retrain=False | 0.28 s | optimized path |
