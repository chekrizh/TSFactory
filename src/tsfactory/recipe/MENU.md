# MENU: what a recipe can say

A recipe is a YAML file: your branch's recipes/<family>.yaml (train_config.yaml is the base the zero run starts from).
`forecast.py` (fixed) reads the recipe on every forecast window, trains on that window's past only and writes
the forecast. It is built on Darts 0.48.1. Any Darts class can be named, with any of its constructor arguments.

## When to use what (cards)

Each option has a card, `kit/tricks/<name>.md`: when to use it, when not, a default, what we saw on real tasks, how to
tell it helped, the source. Open the card before you use an option. "x% better / worse" in a card is against the same
recipe without the option. fit.val_length, predict.num_samples and the other plain settings below have no card. One
line each here:

| Option | Use when | Card |
|---|---|---|
| target log1p | non-negative target, spread grows with level; not with leading zeros or many zeros | log1p |
| target diff | trees/linear on trending series; not for statistical or foundation models | diff |
| target mase_scale, Scaler, BoxCox | global model on series of very different size; torch inputs | mase_scale |
| target level_scale | global model, series of very different size whose level drifts | level_scale |
| target relative_to | target moves with a reference (feedstock, benchmark) and the ratio is steadier | relative_to |
| series own_start | series start at different dates, early part padded with zeros | own_start |
| series fill | seasonal: closures in a strongly seasonal series; zero: a gap means nothing happened | fill |
| series train_length | a regime change makes old data misleading; keep 2 years when a yearly pattern matters | train_length |
| series group_by | groups behave differently and each has many series; global models only | group_by |
| series joint_targets | tied targets of one id, multivariate model | joint_targets |
| fit sample_weight | slow drift, recent data matters more, whole history still useful | sample_weight |
| covariates on/off | a model regresses on a weak covariate; models that ignore covariates: no effect | covariates |
| step fourier | a long or second season lags cannot reach (yearly in daily data) | fourier |
| step rolling | global trees on noisy series (smoothed level, volatility) | rolling |
| step columns | some covariates are noise for this target | columns |
| step hold_last | a slow column (price, rate) the target reacts to within the horizon | hold_last |
| step covariate_changes | the target reacts to a change of a column, not its level | covariate_changes |
| ensemble | 2-5 members, each close to the best, erring differently; mean, median or trimmed mean | ensemble |
| ensemble select | drop members worse than a simple baseline (screen) or after an error jump (islands) | ensemble_select |
| ensemble by_horizon, by_calendar | members lead on different steps (near / far) or days (weekday / weekend) | ensemble_segments |
| ensemble quantiles | quantile metric (WQL, SQL): how member quantiles combine; median per level first | ensemble_quantiles |
| ensemble learned weights | worth considering: weights learned on inner windows (inverse error, stacking, ...), bias correction | ensemble_learned |
| post clip_nonneg | counts, sales, volumes (the default) | clip_nonneg |
| post shrink_to_last | near random walk, model drifts from the last value early; not with a short season | shrink_to_last |
| post curve_shape | a known future curve carries the target's shape (futures curve, plan) | curve_shape |
| post cap_after_jump | rare level shifts the model extrapolates; not daily/hourly data with a strong pattern | cap_after_jump |
| tune | last, on the leader, 1-3 parameters with a reason | tune |
| guard | the task expects real jumps above 3x the last season (raise it) | guard |

## Recipe keys

```yaml
seed: 0                    # numpy / torch / random seed
series:
  train_length: null       # keep only the last N points of each series (null: all)
  own_start: false         # start each series at its first non-zero value (zeros before it: not open yet)
  joint_targets: false     # several target columns: one multivariate series per id (if the model supports it)
  fill: auto               # gaps in target and covariates: auto (linear interpolation), seasonal (value one season
                           # earlier, the rest interpolated) or zero
  group_by: null           # a static column: one model per group of series (store type, region); null = all together
target: []                 # target transform, steps in order; forecasts are mapped back in reverse order:
                           #   {log1p: {}}      model log(1 + y), mapped back with expm1 (non-negative targets only)
                           #   {diff: d}        model y_t - y_{t-d} (1: trend, $season: seasonal difference), integrated
                           #                    back. Trees cannot extrapolate a trend: use diff with them on trending series
                           #   {mase_scale: {}} divide each series by its seasonal-naive MAE, multiply back after: every
                           #                    series then weighs the same in a global model, as it does in MASE
                           #   {level_scale: {window: N}}  divide each series by the mean of its last N values before
                           #                    the cut (default N = horizon), multiply back after: the model learns
                           #                    the shape, not the level; a series with level ~0 or below is left as is
                           #   {darts: {class: Scaler}}  any Darts transformer, fitted per series, inverted after
                           #                    ({class: BoxCox, params: {lmbda: 0.5}}; not Diff: use the diff step)
                           #   {relative_to: {column: price, future: last, min_history: 1, log: false}}  model
                           #                    y / a covariate (a price, a futures quote; log: log(y / covariate)),
                           #                    multiplied back by its value at the cut (future: last) or its known
                           #                    future values (known; a known column). A series whose column is not
                           #                    positive over its history is left as it is
                           # e.g. [{log1p: {}}, {diff: 1}]
covariates:
  past: true               # past_dynamic_columns -> past_covariates. Regression models (LightGBM, ...): only with
                           # lags_past_covariates; torch and foundation models (Chronos-2, TiDE, ...) use them directly
  future: true             # known_dynamic_columns -> future_covariates. Regression models: only with
                           # lags_future_covariates; StatsForecastModel/AutoARIMA/Prophet regress on them automatically
                           # (ETS/ARIMA + linear regression on the covariates); Chronos-2 uses them natively
  static: false            # static.csv -> static covariates (categoricals encoded automatically)
  scale: true              # min-max scale covariates per series (torch models need it; trees don't care)
  steps: []                # covariate steps in order:
                           #   {fourier: [{period: 24, k: 3}, {period: 168, k: 2}]}  sin/cos calendar terms as future
                           #        covariates; period in steps, may be fractional (52.18 weeks, 365.25 days)
                           #   {rolling: [{function: mean, window: 7}, {function: std, window: 28}]}  window statistics
                           #        of the (transformed) target as extra past covariates (need lags_past_covariates)
                           #   {columns: {past: [a, b], future: [c]}}  only these covariates (a known column may be past)
                           #   {hold_last: {columns: [price]}}  a past column becomes a known future one, held flat at
                           #        its last value. Worth it only if (1) its current level is the best guess of its
                           #        level over the horizon (price, rate, quote, stock level) and (2) the target reacts
                           #        to that level within the horizon. A planned change (price plan, promo calendar)
                           #        is an ordinary known column; a jumpy column (daily temperature) is not for this
                           #   {covariate_changes: {columns: [price], steps: [1, 4], log: false,
                           #                        deviation_from_mean: false | true | N}}
                           #        new covariates price_chg1 = price_t - price_(t-1), ... (log: log changes),
                           #        price_dev = price - its mean so far (true) or over the last N steps; past values only
model:
  class: NaiveSeasonal     # any darts.models class (table below)
  params: {K: $season}     # constructor arguments; $season and $horizon become the task's numbers
  # Lag models (LightGBM, XGBoost, CatBoost, RandomForest, LinearRegression): lags_future_covariates is a window
  # around the day each step forecasts: [-7..7] = known columns from a week before to a week after that day ([0] =
  # that day). The kit turns it into Darts lags for the model's output_chunk_length, so every step also sees the
  # known columns from the forecast date up to its day; Darts' own reading would land a holiday days early.
  # horizon_models: one     # lag models: one (one model for the whole horizon) or groups (one model per group of
  #                         # steps 1, 2-3, 4-7, ...: fresher target lags for the near steps, ~log2(horizon) times the
  #                         # time). The trees zero run picks it on the validation windows (zero/trees/RESULTS.md);
  #                         # a branch keeps it
  # flip: false             # zero-shot foundation models: also forecast -x and take (f(x) - f(-x)) / 2, quantile level k
  #                         # with -x's level 1 - k (Google's timesfm force_flip_invariance); twice the predict time.
  #                         # The zero run sets it for TimesFM-2.5 (zero_models.yaml)
fit:
  val_length: 0            # torch models: last N points as validation series (for EarlyStopping callbacks)
  sample_weight: null      # "linear" or "exponential" (time decay), models with sample-weight support
  n_jobs: null             # CPU cores for local (per-series) models and RandomForest; null = all
  accelerator: auto        # neural (torch) models: auto picks cuda, else mps, else cpu; or name one. Results on
                           # different devices differ slightly
predict:
  num_samples: null        # default: 1 for local models (their own point forecast), 200 for the others; with a
                           # likelihood the point forecast is the median of the samples, and quantiles 0.1..0.9 are
                           # written when there are samples
ensemble: null             # several models combined (stages/combine.py; cards ensemble*):
                           # {models: [<model spec>, ...]   each a spec like `model:` (its own class/params)
                           #  combine: mean | median | trimmed | inverse_error | best | caruana | stacking | subset
                           #           | ewa | hedge   (mean by default; median, trimmed: no learning)
                           #  weights: [..]  fixed weights for mean; trim: 0.2, winsorize: false  for trimmed
                           #  select: [screen, islands]  drop members before combining (ensemble_select)
                           #  by_horizon: [{steps: [1, 3], combine: .., members: [..]}]  per step range
                           #  by_calendar: {by: dayofweek, bags: [[5, 6], [0, 1, 2, 3, 4]], combine: ..}
                           #  quantiles: pool | median | mean | {trimmed: {trim: 1, side: exterior}} | pool_adjusted
                           #  bias_correction: true | {segments: [[1, 3], [4, 12]], slope: false}
                           #  windows: null, step: null   inner windows (null: AutoGluon's 5/3/2 by series count)
                           #  beat_median: true}  a learned combination is used only if it beats the members' median
                           #                      walk-forward on the inner windows; too few windows: equal weights
post: [{clip_nonneg: {}}]  # forecast adjustment, steps in order on each series' combined point forecast (quantiles
                           # follow it):
                           #   {clip_nonneg: {}}  clip at 0 for series whose history is non-negative
                           #   {shrink_to_last: {k: 0.5, form: additive}}  (1 - k) forecast + k last value (tune k
                           #        in 0..1); form: geometric, last^k forecast^(1 - k), for positive levels (prices)
                           #   {curve_shape: {column: futures, steps: 6, weight: 1, form: overlay}}  a known
                           #        covariate's future curve: overlay keeps the forecast's level and adds the curve's
                           #        shape, forecast x (curve_t / curve_1)^weight; blend mixes in the curve scaled to
                           #        the last value, (1 - weight) forecast + weight last curve_t / curve_cut
                           #   {cap_after_jump: {k: 3, rule: median}}  after a jump (last change > k x median |change|)
                           #        the forecast does not go further in the jump's direction than the last value;
                           #        rule: sigma, last log change > k sd: log distance capped at k sd sqrt(step)
tune: null                 # tuning of any recipe values, by the whole recipe's task metric on the last `windows`
                           # horizons of each forecast window's past (rolling origins; never the validation windows),
                           # then the forecast with the best values:
                           # {method: grid | optuna, space: {<recipe path>: [values] | {low, high, log, int}},
                           #  windows: 5, step: null, n_trials: 20, timeout: null (seconds), seed: 0}
                           # paths: model.params.num_leaves, ensemble.models.0.params.n_epochs, target.1.diff,
                           # post.0.shrink_to_last.k, covariates.steps.0.fourier.0.k. grid tries every combination
                           # (lists only); optuna tries n_trials (TPE). Cost: candidates x windows x one fit, per
                           # validation window (a learned ensemble adds its inner fits per member per candidate): the `score` tool with "windows": 1 prints the time of one candidate and an estimate
guard: {max_ratio_to_last: 3}  # always on: every member forecast and the final forecast that is NaN, inf or explosive
                           # (|point forecast| above 3 x the last season's largest |value|) is replaced by the fallback
                           # forecast and recorded in methods.csv. Why 3: a forecast that far above anything recent is
                           # far more often a failed model (diverged training, an integrated diff) than a real jump;
                           # a task that expects such jumps raises it (null switches the ratio check off)
```

Zero-run defaults (zero_run.py): tree, foundation and neural recipes start with a calendar, `add_encoders` with the
datetime attributes the frequency holds (daily: dayofweek, day, month, week, cyclic dayofweek and month; sub-daily:
hour, dayofweek; weekly: week, month; monthly: month; quarterly: quarter), for the models that take future
covariates; trees also get `lags_future_covariates: [-k..k]` (k = min(season, horizon, 7): days around the forecast
day) and `static: true` when
static.csv exists, and `target: [{level_scale: {}}]`. RESULTS.md reports the best model with the calendar off and the
best tree with level_scale off. The trees zero run runs its first lag model (LightGBM) both ways, `horizon_models: one`
and `groups`; the other lag models take the way that scored lower.
CatBoost (`multi_models: false`) gets fewer known-column lags, as its training time grows with their number: the
window around each step's own day and one season before it in full, the days from the forecast date up to that at
doubling gaps (hourly, horizon 168: 182 lags -> 47; a horizon of one season: unchanged). Target and past-column lags
stay in full. Lag lists you write are kept as they are.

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

### blend: a weighted mean (or median) of whole recipes

A recipe with a top-level `blend:` (and only `combine:` and `by_horizon:` beside it) forecasts with each member and
writes the weighted mean of their forecasts (`combine: median`: the weighted median, the first member value in sorted
order whose cumulative weight reaches half; `by_horizon: [{steps: [1, 7], weights: [..], combine: ..}]`: other
weights, one per member in order, or another combine on those steps) (quantile columns too, with the same weights, when every member has the same ones; else the point only).
A member is `{recipe: <path>, weight}` (a recipe of its own, run in the same forecast.py process with its own tune,
ensemble and post steps; not a blend itself) or `{script: <path>, weight}` (`python <path> WINDOW_DIR` on a copy of
the window, writing forecast.csv there in forecast.py's format). Paths are relative to the blend file's folder;
weights need not sum to 1. `tsf train` writes one after the branches, recipes/pool.yaml (kit/pool.py, pool/POOL.md):
a greedy ensemble over every attempt of every branch and every zero-run model, and recipes/dwabi_tsf.yaml (kit/dwabi_tsf.py,
pool/dwabi_tsf.json): the weighted median of the pretrained models, D-wabi's rule. The ensemble branch edits
recipes/ensemble.yaml, a blend that starts as the better of the two. Inside one recipe, `ensemble` (above) is the
tool; a family branch's agent does not write `blend`.

```yaml
blend:
  - {recipe: ../pool/members/trees-e6w1-i3.yaml, weight: 0.6}
  - {recipe: ../pool/members/zero-statistical-AutoETS.yaml, weight: 0.4}
```

## Model families

The families, all reachable by `model.class` (full list and arguments: DARTS_REFERENCE.md):
- naive: NaiveSeasonal (without K: K = the task's season, not darts' default 1, the last value), NaiveDrift, NaiveMean,
  NaiveMovingAverage;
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
`use_longer_projection_head: true` for `output_chunk_length` above 128, but its long head was worse past step 128 than
the short one stepping 128 at a time (the zero run's choice); PatchTST-FM: the zero run rounds `output_chunk_length` up
to whole patches of 16, so the forecast starts on a patch boundary. Cost grows with context length, number of
series and number of covariates: on thousands of series cap the context (`input_chunk_length: [16, 512]`). The zero
run sets the upper end per model (zero/foundation/RESULTS.md says which and why: the longest series, the model's limit,
a context that failed, or one that cost too much here); you may raise it up to the model's own limit (`context` of its
entry in kit/zero_models.yaml) or lower it. On our checks a long context (up to 8192) was about 5% better on average than
512, up to 25% on hourly data; time one window first (`windows: 1` with the score tool). Weights in the cache: Chronos2Model (amazon/chronos-2), TimesFM2p5Model, TimesFM3Model (pass
`accept_license: true`; the licence is non-commercial), TiRex2Model, T0Model, PatchTSTFMModel; and, through their own packages (kit/foundation_models.py, zero-shot only):
Chronos3Model, Toto2Model (no covariates), IAmTimeModel, CiProtoModel, TimestralModel (non-permissive licence),
SimonsModel (known covariates only). Fine-tuning the
Darts ones on the window's past is possible (see the reference).

## Behaviour to know

- Local models (statistical, naive) are fitted per series; global models (regression, torch) on all series at once.
  Series (or target columns) of very different scales in one global model: use the target step `mase_scale` or `{darts: {class: Scaler}}`.
- A series too short for the model, or one the guard rejects (NaN, inf, explosive), gets the fallback forecast
  (seasonal naive; last value when shorter than a season).
- Each series' target ends at its own last observed value (tail gaps are never filled; inner gaps are, by
  `series.fill`); a series that ends before the others is forecast from its own end and the forecast steps are kept. Each window's methods.csv says which model made each series' forecast and why.
- A covariate column with no values is not used; a column empty in one series takes the column's median.
- The task metric is `metric` in data/task.json (MASE, RMSSE, MAE, RMSE, WAPE, MAPE, sMAPE, WQL or SQL; default MASE). Series where it is undefined
  (MASE on a constant or very short history) are scored with a fallback error and reported apart in valid_results.json.
- The point forecast is the median of the samples; ensembles combine point forecasts.
- `tune` runs the whole recipe, and a learned ensemble (cards ensemble_*) each member's pipeline, on the history
  cut before each of the last windows and score the forecast on the original scale with the task metric, as
  validate.py does.
- `series.group_by: <static column>` trains each model separately on each group of series (store type, region);
  groups with one series are fine. Needs that column in static.csv.
- A pipeline run (all validation windows) must finish within the pipeline time limit (60 minutes unless the task
  setup says otherwise), or the iteration is rejected.
- Validation: `validate.py` runs `forecast.py` on the last windows of history exactly as a real forecast runs.
- Forecasting further than `output_chunk_length` with past covariates fails (they would be needed in the future):
  use `output_chunk_length: $horizon` with past covariates or rolling covariate steps.
- `multi_models: true` (default for regression models) trains one model per horizon step: much slower (10-30x at
  horizon 24-60), and on short series it overfits; `horizon_models: groups` gets the near steps' fresh lags at
  ~log2(horizon) models.
- All Darts classes, parameters and their limits: DARTS_REFERENCE.md.
- Cost classes (one fit and forecast): naive and LightGBM / XGBoost / CatBoost: seconds; statistical models: seconds
  to minutes on many series; neural models: tens of seconds to minutes, more with more epochs and longer inputs;
  foundation models zero-shot: seconds to minutes, growing with context and number of series.
