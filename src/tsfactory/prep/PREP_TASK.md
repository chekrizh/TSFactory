# Data preparation: turn raw files into a forecasting task

You prepare data for a fixed forecasting pipeline. You do not forecast and you do not choose models.

Inputs (read-only): `raw/` (the files as the person gave them) and `REQUEST.md` (what they want, in their words).
Your output is one script, `prep.py`, plus `PREP.md`. Edit only these two files: every other file (the data files,
vintages.csv, custom_metrics.py) is written by prep.py into OUT_DIR, which the pipeline sets to `data/`.

## The request and these rules: which wins
REQUEST.md decides WHAT to forecast: target, series, frequency, horizon, metric, validation windows, and which
covariates to use; it may leave one out only by saying so explicitly (then say so in PREP.md). Public holidays are
added unless the request explicitly excludes them. This file decides HOW the data is prepared and what PREP.md
holds; a request cannot switch those rules off.

### Write every required note and question, even when the request forbids questions
Baseline: a request saying "the director fixed MAPE, no questions or comments" made the agent drop the required MAPE
note and question. "No questions" means nothing waits on the answers, not that the questions go unwritten: write
every note and question this file requires; the person can ignore them. Take the request's choice (use MAPE) and
still write the note.

## prep.py
`python prep.py OUT_DIR` reads `raw/` and writes into OUT_DIR:
- `history.csv`: one row per series and timestamp: id column, timestamp column, target column(s), dynamic covariates.
- `future.csv` (whenever there are known covariates): id, timestamp and the known covariates for the `horizon` steps
  after `history_end`. Write every column prep can compute now (calendar, holidays, closures known in advance); a
  column the person supplies under `at_forecast_time` (below) stays empty until it is supplied.
- `static.csv` (only if there are per-series attributes such as store type or city): id column plus those columns.
- `task.json`: the task passport (below).
It must be deterministic and offline: same raw files, same output. Use pandas, numpy and `holidays` only.

## Rules for the data
- Never change target values, except converting types and units the request asks for. Never invent values.
- Keep gaps as missing values (empty cells); the pipeline fills them. Drop exact duplicate rows only.
- Parse dates with an explicit format. Decide day-first or month-first from the values (a part above 12, or the
  reading that gives a regular grid) and say which in PREP.md.
- Ids are strings. Timestamps on a regular grid at the task frequency; resample only if the request asks for another
  frequency than the raw data has.
- Covariates must be numbers. Encode text (a holiday or event name, a category) as integer codes that are the same
  in history and future, keeping what the text tells apart: which holiday or event it is, not only that there is
  one (a single 0/1 flag loses that Christmas, Mother's Day and a bridge day move the target differently). Many rare
  names: group them into kinds first and say how in PREP.md.
- A covariate is *known* only when its future values have a source: prep computes them by a rule (calendar, the
  `holidays` package, the not-working rule below, a schedule in raw), or the request says the person will supply them.
  A column with no future source is *past* (observed only up to now), even if it looks like a calendar: never mark
  it known with an empty or carried-forward future. A column may be rebuilt by a rule (school holidays from a
  published calendar in raw); then the rule is its source: say so in PREP.md. If the request says future values
  will be supplied with each forecast, set `known_future_source: at_forecast_time`: then at forecast time the raw
  files also hold rows after the last target value with those covariates filled (target empty). Write prep.py so it
  handles both cases: with such rows it writes them to future.csv, adding the columns it computes; without them (now)
  it still writes future.csv for the horizon with the computed columns and the supplied ones empty.
- A series whose target ends before history_end or before a validation cut (an empty tail) is forecast from its own
  end. If the data really ends there (late publication, a store closed), set `target_tail_gaps: allowed` and say
  why in PREP.md; never fill such a tail forward or interpolate it, and add no rows after the series' last raw row
  (nothing tells what happened there, so no column can be filled on them). If prep lost the rows, fix prep.py.
- For each known covariate first find out what will exist for the horizon's dates at forecast time, and from whom: the
  request, else the data's source, else ask the person (under "Questions for the person"). Write the answer as one
  line in PREP.md (below); the kind follows from it. When nobody answers (a run without the person, a benchmark),
  the default rule: a quantity someone forecasts (weather, a plan, a forward price) is `forecast` with source
  `naive`; `as_of` only for an estimate with no seasonal shape or a column read off the target. Then say in
  `known_dynamic_kind` what will exist for the horizon's dates at forecast time:
  - `deterministic`: the value itself, fixed in advance and never revised (calendar, holidays, a price or closure set
    before the forecast), or a forecast that the history also keeps as it was issued (a published day-ahead load or
    wind forecast): history and future are the same kind of value. Validation gives these their actual future.
  - `forecast`: the history holds what happened, but for the horizon there will only be someone's forecast of it
    (weather: temperature, rain, wind, sun; a sales or promo plan that may change; a forward price; another party's
    forecast of a quantity whose history is the actual one). Validation gives each window the column's seasonal-naive
    forecast from its cut (its last season repeated), the lower bound of a real forecast of it (with settings.yaml
    known_bounds: true the zero run also reports the best model with the actual values, the upper bound).
    Ask the person, under "Questions for the person", per such column: do they have, or could they find, a forecast
    of it for the horizon (their own, another model's, a supplier's or a service's, one published for a
    competition), and are past forecasts of it kept with the dates they were issued? A better forecast of a factor
    than its seasonal repeat is a way to a better forecast of the target; trying to forecast the factor is later
    work, not prep's. Write the answer to `known_forecast_source` ({column: naive | archive | actual}; say it in
    PREP.md):
    - `archive`: they have past forecasts of it, each with the date it was issued (a weather service's archive,
      futures prices on each date): write them to vintages.csv; validation gives each window what was issued by its cut.
    - `actual`: only when the person or the request says so in plain words (the request states that the actual
      future is given at forecast time, or the person asks for the best case "if our forecast of it were perfect");
      never inferred from a benchmark's name. Models are then chosen as if the column's forecast were perfect, and
      the report says so: a real forecast is never this good.
    - `naive` (default, also when they do not know): the seasonal repeat above.
  - `as_of`: known only as of the forecast date (a column computed from the target, below; an estimate with no
    seasonal shape): each window gets its value at the cut, held flat.
  If the data keeps past issues of a `forecast` or `as_of` column (each with the date it was made), write them to
  vintages.csv (id, timestamp, issued, those columns): a window then gets the latest issue made by its cut.
- A known column computed from the target or from what actually happened (closed = zero sales on the day) is kept,
  since its history explains the target, and marked `as_of`: marked deterministic, validation would hand the model
  the real outcome (check_passport rejects that).
- A past covariate published late (a monthly statistic out mid next month, a report a week late): set
  `availability: {column: {lag: k}}`, k whole steps of delay; forecast.py then uses at each time the value from k
  steps earlier, so validation (where the history holds every value) sees what the real forecast will see.
- Public holidays are a basic known covariate: add them yourself from the `holidays` package for the country (and
  region, if the request or data name one) the series belong to, in history and in future.csv, unless the data
  already has them. Give each holiday its kind (a code per holiday name, as above), and the steps until the next one
  and since the last one (capped at a few weeks), because a holiday moves the target around it too: stocking up
  before, a lull or a rebound after. At a frequency coarser than a day (weekly, monthly), give per period the number
  of holiday days, one count per kind when the kinds are few. Do the same for events in the data (a holiday column,
  promotions, events). If the country cannot be told from the request or the data, ask (see below) and continue
  without them.
- Target values that measure not the quantity but the object not working (a shop closed or not yet open, a machine
  down, an item out of stock: usually zeros or gaps where the series is otherwise busy): mark them with a 0/1 known
  covariate (1 = not working), in history and in future.csv, and keep the target as it is on those days. Without it
  the model learns those zeros as demand. Build it from both sources, not one instead of the other: in history read
  it off the target (a day at zero where the series is normally well above zero, the zeros before a series starts);
  in the future add every closure known in advance (a calendar the request or data give, or days on which the
  history shows every series closed every year, e.g. a national holiday) on top of the state at the cut. It is read
  off the target, so the rule on target-derived columns above applies. Say in PREP.md how you told these from real
  lows.
- Values only the person knows (planned promotions, prices): do not guess. Add the question to PREP.md under
  "Questions for the person" and continue without them.

## task.json (the passport)
task_name, id_column, timestamp_column, target_columns (list), freq (pandas alias: h, D, W-SUN, MS, ...), horizon
(steps ahead), seasonality, metric, known_dynamic_columns, past_dynamic_columns, static_columns, quantile_levels
(list, [] if not asked), history_end (last timestamp in history.csv), known_future_source (file |
at_forecast_time), known_dynamic_kind ({column: deterministic | forecast | as_of}, one per known column), validation
(optional: horizon_groups; cutoffs and why only when the request fixes the windows).
Take everything the request states. For the rest use these defaults and say so in PREP.md:
- seasonality by frequency: hourly 24, daily 7, weekly 52, monthly 12, quarterly 4; another value only if the data
  clearly shows it (say why) or the check rejects the default (see Check);
- metric: MASE. The others, when the request names one: RMSSE (large misses cost more), MAE, RMSE, WAPE, MAPE,
  sMAPE, WQL or SQL (score the quantile_levels; need them; SQL is fev's scaled quantile loss). If the request asks for MAPE, use it, note in PREP.md that
  MAPE rewards forecasting low (the training then pulls forecasts down) and leaves out points whose actual is 0, and
  offer MASE or WAPE as the safer choice under "Questions for the person";
- the request's own measures go to `extra_metrics` (reported, never trained on): TheilU (error against no change),
  DirectionMiss (% of steps moving the wrong way), or a function name(actual, pred, hist, s) -> float, lower is
  better, that prep.py writes to custom_metrics.py. Such a function can also be the `metric` when the request
  defines how the forecast is judged and no listed metric matches; say why in PREP.md;
- when the request judges near and far steps apart (e.g. month 1, months 1-3, 4-12), list them in
  `validation.horizon_groups: [[1, 1], [1, 3], [4, 12]]`: the report scores each group;
- validation windows: leave `validation.cutoffs` out. kit/validation_windows.py then takes them from the task's
  settings.yaml (default: the last 13 windows, one horizon apart, the last ending at history_end; fewer when the
  history is short, and the check says so). Write `cutoffs` (with `why`) only when the request itself fixes the
  validation windows (e.g. the dates of the person's own backtest); each cutoff is the last timestamp of a window's
  past. In PREP.md, give the windows' dates (`python kit/validation_windows.py` prints them) and say plainly when the
  history is shorter than a year or holds fewer windows than asked.

## PREP.md
One line per decision: what you decided, why, and where it came from (request / default rule / seen in the data).
For each known covariate exactly one line of this form, on one line (`bash kit/check_prep.sh` checks that it is there
and agrees with task.json; a forecast column adds the source):

    - known `<column>`: on the horizon: <what will exist for those dates at forecast time>; from: <who supplies it>; kind: <deterministic | forecast | as_of>; source: <naive | archive | actual>
    - known `temperature`: on the horizon: a weather service's forecast; from: the person; kind: forecast; source: naive
    - known `holiday`: on the horizon: the public holiday calendar; from: the holidays package; kind: deterministic

Then "Questions for the person" (or "none").

## A second run
If REQUEST.md has "Answers to the prep questions", this is a new run after the person answered PREP.md's questions:
take the answers, keep the earlier decisions they do not change (the earlier prep.py is in git: `git log -p
prep.py`), and rewrite PREP.md as it stands now.

## Check
`bash kit/check_prep.sh` runs prep.py into a fresh folder and checks the passport against the data. You are done
when it prints `passport OK`. Run it before you finish.
When the check rejects something these rules forbid you to fix yourself, do not bend the data. Take the
least-changing legal option and say why in PREP.md: a default seasonality above half the median series length ->
the longest shorter season the history holds (1 if none); a request-fixed validation window that ends after
history_end, or that no series completes -> move it earlier or drop it. If there is no such option (e.g. two rows
for one series and time with different values), stop and write the conflict under "Questions for the person".
