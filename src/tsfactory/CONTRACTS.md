# Contracts between the stages

## Data prep → training (prep stage → training stage)
The prep stage writes a task folder `data/`:
- `history.csv`: id, timestamp, target column(s), dynamic covariates; numbers only (text is encoded in prep); gaps as
  empty cells; timestamps on the `freq` grid; one row per (id, timestamp); nothing after `history_end`.
- `future.csv`, only when there are known covariates (`known_dynamic_columns` not empty) and `known_future_source` is
  `file` (the default): id, timestamp and every known covariate for `horizon` steps after `history_end`, for every
  series. With no known covariates there is none (the forecast step makes the future timestamps itself).
- `static.csv` (optional): id and per-series attributes.
- `task.json`, the passport: task_name, id_column, timestamp_column, target_columns, freq, horizon, seasonality,
  metric (MASE | RMSSE | MAE | RMSE | WAPE | MAPE | sMAPE | WQL | SQL, default MASE; WQL and SQL need quantile_levels),
  known_dynamic_columns, past_dynamic_columns, static_columns,
  quantile_levels, history_end, known_future_source (file | at_forecast_time), known_dynamic_kind ({column:
  deterministic | forecast | as_of}, one per known column; validation gives a forecast column its seasonal-naive
  forecast from the cut (the lower bound) and an as_of column its value at the cut, held flat),
  known_forecast_source (optional, {forecast column: naive | archive | actual}, default naive: what validation gives
  a forecast column for the horizon; archive takes its past forecasts from vintages.csv; actual, the person's choice,
  its actual future, and the reports say the scores are optimistic),
  validation (optional) {cutoffs, why}: only when the request fixes the windows; without them
  kit/validation_windows.py chooses them from settings.yaml `validation` (default the last 13, one horizon apart).
  availability (optional, {past column: {lag: k}}: published k steps late; forecast.py shifts it by k).
  extra_metrics (optional, reported only), validation.horizon_groups (optional, [[first, last] step, ...], reported
  only).
  target_tail_gaps: allowed (optional): some series' target ends before a cut on purpose (late publication, a
  closed store); each is then forecast from its own end. Without it check_passport rejects such tails.
- `vintages.csv` (optional): past issues of as_of or forecast columns (id, timestamp, issued, columns); a validation window
  takes the latest issue made by its cut.
- `custom_metrics.py` (optional): a metric not built in, as a function named in `metric` or `extra_metrics`
  (kit/metrics.py).
- `PREP.md`: every decision with its source (request / default rule / data), and questions for the person.
Training starts only when `kit/check_passport.py data` exits 0. validate.py and forecast.py read the passport and decide
nothing themselves.

## Forecast output (forecast.py → validate.py / caller)
`forecast.csv`: id, timestamp, one column per target with the point forecast (median), and `target|q` columns for
each quantile level q in the passport when the model gives samples. One row per series and forecast step.
`methods.csv` next to it: per series and model, `model` or `fallback: <reason>`.
A free branch's own `forecast.py` (`python free_par/forecast.py WINDOW_DIR`) follows the same contract; validate.py
runs it instead of kit/forecast.py when `$FORECAST` names it. So does the custom baseline's
(`custom_baseline/forecast.py`, `tsf custom-baseline`), scored by `kit/zero_run.py --custom` into
`zero/custom_baseline/` (results.json with `best` and `reproduction`, runs/custom_baseline.json and .pool.csv).

## Validation output (validate.py → AutoHelix gates, pool)
`output/valid_results.json`: the score (`valid_score`), `forecast_changed` (0 when the forecasts moved less than
metrics.MOVE_MIN from the last accepted step's), baselines, noise check, error analysis. `output/pool.csv`: every
window's forecast and actual per series, step and target; kit/pool.py and kit/dwabi_tsf.py blend these after the branches.

## What each agent may change
- Prep agent: `prep.py` and `PREP.md`.
- Family branch: only `recipes/<family>.yaml`, with models of its family (`--family` and the settings may rule some
  out).
- Free branch free-par: anything inside `free_par/` (its forecast.py, recipe, own code); no package installs.
- Free branch custom-baseline-branch: anything inside `custom_baseline_branch/` (a copy of `custom_baseline/`, which
  no agent changes); no package installs.
- Ensemble branch: only `recipes/ensemble.yaml`, a `blend:` of forecasts that already exist (members, weights, mean or
  median, per step range); no new models.

`kit/` (forecast.py, validate.py, metrics.py, ...), the data, the passport and `settings.yaml` are fixed for every
training agent. A step is kept only if its forecasts changed and its validation score is at least 0.5% better than
the last kept one; a family branch must also try the recipe stages in order (kit/stage_gate.py).
