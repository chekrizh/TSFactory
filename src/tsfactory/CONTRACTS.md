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
  metric (MASE | RMSSE | MAE | RMSE | WAPE | MAPE | sMAPE | WQL, default MASE; WQL needs quantile_levels),
  known_dynamic_columns, past_dynamic_columns, static_columns,
  quantile_levels, history_end, known_future_source (file | at_forecast_time), known_dynamic_kind ({column:
  deterministic | as_of}, one per known column; validation gives an as_of column its value at the cut, held flat),
  validation (optional) {cutoffs, why}: only when the request fixes the windows; without them validate.py takes
  AutoGluon's default (the last 5/3/2 windows, one horizon apart; metrics.auto_cuts).
  availability (optional, {past column: {lag: k}}: published k steps late; forecast.py shifts it by k).
  data/vintages.csv (optional): past issues of as_of columns (id, timestamp, issued, columns); a validation window
  takes the latest issue made by its cut.   extra_metrics (optional, reported only), validation.horizon_groups (optional, [[first, last] step, ...], reported
  only); a metric not built in is a function in data/custom_metrics.py (kit/metrics.py).
  target_tail_gaps: allowed (optional): some series' target ends before a cut on purpose (late publication, a
  closed store); each is then forecast from its own end. Without it check_passport rejects such tails.
- `PREP.md`: every decision with its source (request / default rule / data), and questions for the person.
Training starts only when `kit/check_passport.py data` exits 0. validate.py and forecast.py read the passport and decide
nothing themselves.

## Forecast output (forecast.py → validate.py / caller)
`forecast.csv`: id, timestamp, one column per target with the point forecast (median), and `target|q` columns for
each quantile level q in the passport when the model gives samples. One row per series and forecast step.
`methods.csv` next to it: per series and model, `model` or `fallback: <reason>`.

## What the training agent may change
Only its branch's recipe, `recipes/<family>.yaml`. `kit/` (forecast.py, validate.py, metrics.py, ...), the data and the
passport are fixed for it.
