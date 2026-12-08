# Data preparation: turn raw files into a forecasting task

You prepare data for a fixed forecasting pipeline. You do not forecast and you do not choose models.

Inputs (read-only): `raw/` (the files as the person gave them) and `REQUEST.md` (what they want, in their words).
Your output is one script, `prep.py`, plus `PREP.md`. Edit only these two files.

## prep.py
`python prep.py OUT_DIR` reads `raw/` and writes into OUT_DIR:
- `history.csv`: one row per series and timestamp: id column, timestamp column, target column(s), dynamic covariates.
- `future.csv` (only when known covariates have values you can compute for the forecast period, e.g. calendar or
  public holidays): id, timestamp and the known covariates for the `horizon` steps after `history_end`.
- `static.csv` (only if there are per-series attributes such as store type or city): id column plus those columns.
- `task.json`: the task passport (below).
It must be deterministic and offline: same raw files, same output. Use pandas, numpy and `holidays` only.

## Rules for the data
- Never change target values, except converting types and units the request asks for. Never invent values.
- Keep gaps as missing values (empty cells); the pipeline fills them. Drop exact duplicate rows only.
- Ids are strings. Timestamps on a regular grid at the task frequency; resample only if the request asks for another
  frequency than the raw data has.
- Covariates must be numbers. Encode text (a holiday name, a category) as numbers: a 0/1 flag or integer codes that
  are the same in history and future.
- A covariate is *known* when its future values exist at forecast time (calendar, holidays, planned prices the request
  says will be given); otherwise it is *past* (observed only up to now). If the request says future values will be
  supplied with each forecast, set `known_future_source: at_forecast_time`: then at forecast time the raw files also
  hold rows after the last target value with those covariates filled (target empty), and prep.py must write those
  rows to future.csv. Write prep.py so it handles both: raw files without such rows (now) and with them (later).
- Public holidays are a basic known covariate: add them yourself, a 0/1 flag (1 on a holiday date) from the `holidays` package for
  the country (and region, if the request or data name one) the series belong to, in history and in future.csv. If
  the country cannot be told from the request or the data, ask (see below) and continue without them.
- Closures (a series regularly or temporarily closed, e.g. a shop on Sundays): a 0/1 known covariate (1 = closed),
  in history and in future.csv; keep the target 0 on those days.
- Values only the person knows (planned promotions, prices): do not guess. Add the question to PREP.md under
  "Questions for the person" and continue without them.

## task.json (the passport)
task_name, id_column, timestamp_column, target_columns (list), freq (pandas alias: h, D, W-SUN, MS, ...), horizon
(steps ahead), seasonality, metric, known_dynamic_columns, past_dynamic_columns, static_columns, quantile_levels
(list, [] if not asked), history_end (last timestamp in history.csv), known_future_source (file | at_forecast_time),
validation: {cutoffs: [...], why: "..."}.
Take everything the request states. For the rest use these defaults and say so in PREP.md:
- seasonality by frequency: hourly 24, daily 7, weekly 52, monthly 12, quarterly 4; another value only if the data
  clearly shows it (say why);
- metric: MASE. The others, when the request names one: RMSSE (large misses cost more), MAE, RMSE, WAPE, MAPE,
  sMAPE, WQL (scores the quantile_levels; needs them). If the request asks for MAPE, use it and note in PREP.md that
  MAPE rewards forecasting low (the training then pulls forecasts down) and leaves out points whose actual is 0; offer
  MASE or WAPE as the safer choice under "Questions for the person";
- validation windows: 3 to 5 windows; each cutoff is the last timestamp of a window's past, the window is the
  `horizon` steps after it. Place them at the end of history, one horizon apart, the last one ending at history_end.
  If the history covers more than a year and the series have a yearly cycle, put some windows on the same calendar
  dates one year before the forecast period instead, so validation covers the same part of the season as the
  forecast. Every window must lie inside history.

## PREP.md
One line per decision: what you decided and where it came from (request / default rule / seen in the data). Then
"Questions for the person" (or "none").

## A second run
If REQUEST.md has "Answers to the prep questions", this is a new run after the person answered PREP.md's questions:
take the answers, keep the earlier decisions they do not change (the earlier prep.py is in git: `git log -p prep.py`),
and rewrite PREP.md as it stands now.

## Check
`bash kit/check_prep.sh` runs prep.py into a fresh folder and checks the passport against the data. You are done when it
prints `passport OK`. Run it before you finish.
