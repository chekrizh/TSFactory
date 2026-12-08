# MENU: what a recipe can say

A recipe is a YAML file: your branch's recipes/<family>.yaml (train_config.yaml is the base the zero run starts from).
`forecast.py` (fixed) reads the recipe on every forecast window, trains on that window's past only and writes
the forecast. It is built on Darts 0.48.1. Any Darts class can be named, with any of its constructor arguments.

## Recipe keys

```yaml
seed: 0                    # numpy / torch / random seed
series:
  train_length: null       # keep only the last N points of each series (null: all)
  joint_targets: false     # several target columns: one multivariate series per id (if the model supports it)
  log1p: false             # model log(1 + y), forecast mapped back with expm1 (non-negative targets only)
  diff: 0                  # model y_t - y_{t-d} (1: trend, $season: seasonal difference), forecasts integrated back.
                           # Trees cannot extrapolate a trend: use diff with them on trending series
  fill: auto               # gaps in target and covariates: auto (linear interpolation), seasonal (value one season
                           # earlier, the rest interpolated) or zero
  clip_nonneg: true        # clip forecasts at 0 for series whose history is non-negative
  mase_scale: false        # divide each series by its seasonal-naive MAE before training, multiply back after:
                           # every series then weighs the same in a global model, as it does in MASE
  group_by: null           # a static column: one model per group of series (store type, region); null = all together
covariates:
  past: true               # past_dynamic_columns -> past_covariates. Regression models (LightGBM, ...): only with
                           # lags_past_covariates; torch and foundation models (Chronos-2, TiDE, ...) use them directly
  future: true             # known_dynamic_columns -> future_covariates. Regression models: only with
                           # lags_future_covariates; StatsForecastModel/AutoARIMA/Prophet regress on them automatically
                           # (ETS/ARIMA + linear regression on the covariates); Chronos-2 uses them natively
  static: false            # static.csv -> static covariates (categoricals encoded automatically)
  scale: true              # min-max scale covariates per series (torch models need it; trees don't care)
  fourier: []              # sin/cos calendar terms as future covariates: [{period: 24, k: 3}, {period: 168, k: 2}]
                           # period in steps, may be fractional (52.18 weeks, 365.25 days)
features:
  rolling: []              # window statistics of the target as extra past covariates (need lags_past_covariates):
                           # [{function: mean, window: 7}, {function: std, window: 28}, {function: mean, mode: ewm, com: 3}]
transforms: []             # Darts transformers on the target, fitted per series, inverted after:
                           # [{class: Scaler}], [{class: BoxCox, params: {lmbda: 0.5}}] (not Diff: it cannot be inverted on a forecast)
model:
  class: NaiveSeasonal     # any darts.models class (table below)
  params: {K: $season}     # constructor arguments; $season and $horizon become the task's numbers
  search: null             # grid {param: [values, ...]}; picked by the task metric over the last `search_windows`
  search_windows: 3        #   horizons of each series (rolling origins), then refitted on everything; each candidate
                           #   runs the whole pipeline (log1p, diff, transforms) and is scored on the original scale
fit:
  val_length: 0            # torch models: last N points as validation series (for EarlyStopping callbacks)
  sample_weight: null      # "linear" or "exponential" (time decay), models with sample-weight support
  n_jobs: null             # processes for local (per-series) models; null = all CPU cores
  accelerator: auto        # neural (torch) models: auto picks cuda, else mps, else cpu; or name one. Results on
                           # different devices differ slightly
predict:
  num_samples: null        # default: 1 for local models (their own point forecast), 200 for the others; with a
                           # likelihood the point forecast is the median of the samples, and quantiles 0.1..0.9 are
                           # written when there are samples
ensemble: null             # {models: [<model spec>, ...], combine: mean | median | inverse_error | best,
                           #  weights: [..], windows: 1}
                           # inverse_error / best: each member's task-metric error on the last `windows` horizons decides
                           # each member is a spec like `model:` (its own class/params/search)
```

Nested objects inside `params` are built the same way: `{class: Name, params: {...}}` is looked up in darts.models,
Darts transformers, Darts likelihood models, `torch.nn` (losses), and `pytorch_lightning.callbacks`. Examples:

```yaml
model:   # global LightGBM, direct strategy, L1 objective, calendar encoders
  class: LightGBMModel
  params:
    lags: [-1, -2, -3, -7, -14, -28]
    lags_future_covariates: [0]
    output_chunk_length: $horizon
    multi_models: false
    objective: l1
    add_encoders: {cyclic: {future: [dayofweek, month]}}
    random_state: 0
    verbose: -1

model:   # torch model with a loss and early stopping (fit.val_length must be > 0)
  class: NHiTSModel
  params:
    input_chunk_length: 96
    output_chunk_length: $horizon
    n_epochs: 50
    loss_fn: {class: L1Loss}
    pl_trainer_kwargs: {callbacks: [{class: EarlyStopping, params: {monitor: val_loss, patience: 5}}]}
    random_state: 0

model:   # any statsforecast model through Darts: name it as a string, its arguments in model_kwargs
  class: StatsForecastModel
  params: {model: MSTL, model_kwargs: {season_length: [24, 168]}}
```

## Model families

The families, all reachable by `model.class` (full list and arguments: DARTS_REFERENCE.md):
- naive: NaiveSeasonal, NaiveDrift, NaiveMean, NaiveMovingAverage;
- statistical (local, per series): StatsForecastModel with any statsforecast model by name (AutoETS, AutoTheta,
  AutoARIMA, AutoCES, MSTL, ...), ExponentialSmoothing, Theta, Prophet, Croston, TBATS;
- trees and linear (global, lags as features): LightGBMModel, XGBModel, CatBoostModel, RandomForestModel,
  LinearRegressionModel, SKLearnModel;
- neural (global, torch): NHiTSModel, NBEATSModel, TiDEModel, TFTModel (needs future covariates or
  `add_relative_index: true`), TSMixerModel, DLinearModel, NLinearModel, RNNModel, BlockRNNModel, TCNModel,
  TransformerModel, and NeuralForecastModel (any neuralforecast architecture by name in `model`, e.g. PatchTST);
- foundation (pretrained, below).

## Foundation models (pretrained, offline weights in the Hugging Face cache)

Zero-shot by default (fit is instant; fine-tuning is `enable_finetuning` and costs minutes). `input_chunk_length` may be a
range `[min, max]`; `output_chunk_length` up to the model's limit (see the reference); TimesFM-2.5 needs
`use_longer_projection_head: true` for `output_chunk_length` above 128. Cost grows with context length, number of
series and number of covariates: on thousands of series cap the context (`input_chunk_length: [16, 512]`). Weights in the cache: Chronos2Model (amazon/chronos-2), TimesFM2p5Model, TimesFM3Model (pass
`accept_license: true`; the licence is non-commercial), TiRex2Model, T0Model, PatchTSTFMModel. Fine-tuning them on
the window's past is possible (see the reference).

## Behaviour to know

- Local models (statistical, naive) are fitted per series; global models (regression, torch) on all series at once.
  Series (or target columns) of very different scales in one global model: use `series.mase_scale: true` or a Scaler.
- A series too short for the model, or one the model returned NaN for, gets the fallback forecast (seasonal naive;
  last value when shorter than a season). Each window's methods.csv says which model made each series' forecast and why.
- A covariate column with no values is not used; a column empty in one series takes the column's median.
- The task metric is `metric` in data/task.json (MASE, RMSSE, MAE, RMSE, WAPE, MAPE, sMAPE or WQL; default MASE). Series where it is undefined
  (MASE on a constant or very short history) are scored with a fallback error and reported apart in valid_results.json.
- The point forecast is the median of the samples; ensembles combine point forecasts.
- `model.search` and `ensemble.combine: inverse_error | best` run the member's whole pipeline on the history cut before
  each of the last windows and score the forecast on the original scale with the task metric, as validate.py does.
- `series.group_by: <static column>` trains each model separately on each group of series (store type, region);
  groups with one series are fine. Needs that column in static.csv.
- A pipeline run (all validation windows) must finish within the pipeline time limit (60 minutes unless the task
  setup says otherwise), or the iteration is rejected.
- Validation: `validate.py` runs `forecast.py` on the last windows of history exactly as a real forecast runs.
- Forecasting further than `output_chunk_length` with past covariates fails (they would be needed in the future):
  use `output_chunk_length: $horizon` with past covariates or rolling features.
- `multi_models: true` (default for regression models) trains one model per horizon step: much slower.
- All Darts classes, parameters and their limits: DARTS_REFERENCE.md.
- Cost classes (one fit and forecast): naive and LightGBM / XGBoost / CatBoost: seconds; statistical models: seconds
  to minutes on many series; neural models: tens of seconds to minutes, more with more epochs and longer inputs;
  foundation models zero-shot: seconds to minutes, growing with context and number of series.
