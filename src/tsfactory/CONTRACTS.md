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
  quantile_levels, history_end, known_future_source (file | at_forecast_time), validation {cutoffs, why}.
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
