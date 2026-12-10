# Pipeline stages: how new forecasting tricks plug into the recipe

Status: agreed in principle on 2026-12-09; implemented on branch tricks-night (2026-12-09), see
"Implemented" at the end. Not yet tested by an agent on real tasks.

## Why

`forecast.py` runs the same five stages for every forecast. Today they are inlined in one function
(`run_member`, forecast.py:315), with one `if` per recipe key. Each new trick (relative_to, shrink_to_last,
hold_last, curve_shape, by_horizon, ...) would add another `if` in the middle of it.

Goal: the stages stay fixed. A trick is a small named function inside one stage, and the recipe lists the tricks of
each stage in order. Adding a trick then needs one function, one registry entry, one MENU line and one test.
The stage code stays as it is.

## Where this comes from

This is the common shape of forecasting libraries. We copy the shape only and stay on Darts:

- sktime: `TransformedTargetForecaster` transforms the target before the model and inverts the forecast after it, and
  post-processes the forecast. `FallbackForecaster` provides a fallback forecast, `FhPlexForecaster` uses a different
  forecaster per horizon step, `ForecastX` forecasts covariates first, and `ForecastingOptunaSearchCV` tunes
  parameters of the whole pipeline.
- Nixtla mlforecast: `target_transforms` is a list of objects with `fit_transform` / `inverse_transform`.
- Darts: invertible `DataTransformer` and `Pipeline`, per series only (we already accept them in `transforms`).

## The five stages

| # | Stage | Where | Question it answers | Today | New tricks |
|---|---|---|---|---|---|
| 1 | Data preparation | prep.py, passport, check_passport.py | What is known, and as of which date? | fill, history_end, validation windows (AutoGluon's default), own end per series (target_tail_gaps), known_dynamic_kind, availability, vintages.csv | reference in target units, cutoff_day |
| 2 | Target transform | stages/target.py | What does the model learn? | log1p, diff, mase_scale, darts transformers, relative_to | - |
| 3 | Covariates | stages/covariates.py | Which columns does the model see, past and future? | past/future/static on-off, scale, fourier, rolling, columns, hold_last, covariate_changes | - |
| 4 | Combining models | stages/combine.py | How are several models brought together? | ensemble: mean, median, trimmed, select, by_horizon, by_calendar, learned weights, bias correction, quantile combination; group_by, joint_targets | joint_by, diversity features |
| 5 | Forecast adjustment | stages/post.py | What is done to a finished forecast? | clip_nonneg, shrink_to_last, curve_shape, cap_after_jump | - |

Each option has a card in kit/tricks/ (when to use it, when not, a default, our evidence); MENU.md lists them.

hold_last (09.12): watch it. If agents don't use it or it doesn't help on evals, move it to epoch 2.

The same pattern also applies in three places outside the five stages:

- **Guard (always on, not a recipe option).** Every member forecast and the final forecast are checked. NaN, inf or
  an explosive value (beyond a ratio to the last value or to the history range) is replaced by the fallback forecast
  and recorded in methods.csv. This replaces the NaN-only check (forecast.py:384) and the NaN->0 replacement
  (forecast.py:475).
- **Tuning (one mechanism for the whole recipe).** Grid or Optuna over any recipe path. Replaces `model.search`.
- **Validation report (validate.py, set in the passport, not in the recipe).** Extra baselines and extra report
  metrics are lists too. The agent sees them and cannot change them.

## Interfaces

Each stage keeps a registry `{name: function}` in its own module under `kit/stages/`. An unknown name stops with the
list of known names, as `find_class` does now. A Darts transformer stays usable through a generic `darts` step.

1. **Data preparation** is not code in forecast.py: it is passport fields that prep.py fills and check_passport.py
   checks. validate.py and forecast_new.py then build each window from them (for example, `future.csv` gets the
   vintage known at the cutoff, not the actual value).
2. **Target transform** step: `forward(ys, units, ctx) -> (ys, state)` and `inverse(preds, state) -> preds`. Steps run
   in recipe order, and the inverse runs in reverse order. `relative_to` reads its reference column from the unit's
   covariates, and its inverse multiplies by the reference on the horizon (last value or known future).
3. **Covariates** step: `build(unit, y, ctx) -> unit`, which adds or removes past/future columns. It runs after the
   target transform, because rolling features use the transformed target.
4. **Combining models** (kit/stages/combine.py): `ensemble.models` is a list of member specs. Each member also
   forecasts the last inner windows of the history (12 by default); these forecasts are the member store. `combine`
   names one method; `select`, `by_horizon`, `by_calendar`, `quantiles` and `bias_correction` add to it. Anything
   learned from the store is used only if it beats the members' median walk-forward. Grouping (`group_by` /
   `joint_by`) decides which series are trained together and stays here.
5. **Forecast adjustment** step: `apply(forecast, unit, ctx) -> forecast`. `forecast` is an array of shape (horizon,
   components, samples), and `unit` gives access to the history and the known future. The step runs on the combined
   forecast of each series, before quantiles are written.

### Recipe shape

```yaml
target:      [{relative_to: {column: futures, future: last, min_history: 26}}, {log1p: {}}, {diff: 1}]
covariates:  {past: true, future: true, static: false, scale: true,
              steps: [{fourier: {period: 52.18, k: 3}}, {hold_last: {columns: [futures]}}]}
model:       {class: LightGBMModel, params: {...}}
ensemble:    {models: [...], combine: median, select: [screen], quantiles: median}
post:        [{shrink_to_last: {k: 0.5}}, {clip_nonneg: {}}]
tune:        {method: grid, space: {post.0.shrink_to_last.k: [0, 0.25, 0.5, 1]}, windows: 12}
```

### Tuning

- **Method:** `grid` (all combinations) or `optuna` (TPE sampler, `n_trials`, `timeout`, `seed`, pruning on the first
  windows). Optuna is already in requirements.lock.
- **Search space:** any recipe path, so k in shrink_to_last, the weight in curve_shape and LightGBM `num_leaves` are
  tuned the same way.
- **Scoring:** the whole recipe on rolling windows inside the window's past (as `holdout_score` today). Validation
  windows are never used for tuning.
- **Defaults:** more windows than now (code remark 3.6), and an estimate of the tuning time printed by
  `validate.py --windows 1` (code remark 3.10).

## Existing keys after the move

| Today | After |
|---|---|
| series.log1p / diff / mase_scale, transforms | target: [...] |
| covariates.fourier, features.rolling | covariates.steps |
| series.clip_nonneg | post: [{clip_nonneg: {}}] (default list keeps today's behaviour) |
| model.search, search_windows | tune |
| fallback on NaN/inf only, final NaN->0 | guard (always on) |
| series.fill | stays for internal gaps; tail gaps are not filled (own end per series, remark 3.2) |

Decided (2026-12-09): move the existing keys once, with no aliases for the old names. The project has no
outside users, and internal callers are fixed in the same change (zero_models.yaml, MENU.md, tests, recipes).

## A branch runs until every stage has been tried

Agreed in principle on 2026-12-09. To be checked on the eval: a branch that runs until every stage is tried,
compared with the plain branch.

Today STRATEGY.md lists the stages as advice only. A branch ends at `-n` iterations or at its budget, so agents with
10 iterations never reach tuning (code remark 3.12). Each stage is now its own recipe key, so the branch history
shows which stages the agent has tried.

This needs only AutoHelix's own features (docs/config.md "Stop", docs/phases.md "Command environment"):

- **`-n` and the budget become a ceiling**, not the planned length. AutoHelix stop conditions can only end a run
  early. They cannot extend it.
- **A `stop:` command** (`kit/stages_tried.py`, ~30 lines) reads `$AUTOHELIX_RUN_DIR`: history.jsonl and each
  iteration's recipe diff, rejected iterations included. It exits 0 when every stage has at least one attempt, and 1
  otherwise. An attempt counts as tried even if the gate rejected it. The agent's prompt lists stop commands, so the
  agent sees the condition.
- **The pipeline output** (`observe`, which the agent reads before every decision) prints "stages not tried yet:
  ensemble, tune". No `autohelix hint` is needed.
- **The metric gate is unchanged.** "Tried" does not mean "accepted": a worse ensemble is still rejected.

Limitation from the box: stop commands run only after an accepted iteration. If the last missing stage is tried and
rejected, the branch goes on until its next accepted iteration or its ceiling.

Risk: earlier, forcing the agent to read every skill made results worse. The difference here is that each stage gets one attempt and the gate judges it.

## Order of work

1. Move the existing steps into the stages with no change in behaviour. Check: the ice cream/heater task gives the
   same scores to the last digit for every zero-run model, because runs are deterministic.
2. Guard (closes 3.2-3.4), then tuning (3.6, 3.10), then STRATEGY order (3.12).
3. "Run until every stage is tried" (`stages_tried.py` + the line in the pipeline output), with an eval run against
   the plain branch.
4. Tricks one at a time, each with an eval run. Each one is optional for the agent, never a default.

## Code remarks, checked on commit 65c4c98

| Remark | Status | Where it goes |
|---|---|---|
| 3.1 future.csv gets actuals of known columns (validate.py:85) | real | data preparation: vintages / only deterministic known columns |
| 3.2 tail of target filled forward (forecast.py:120) | real | data preparation: own end per series |
| 3.3 fallback only on NaN/inf (forecast.py:384) | real | guard |
| 3.4 final NaN/inf set to 0 (forecast.py:475) | real | guard |
| 3.5 stale metric list | already fixed (MENU.md:120, CONTRACTS.md:12) | - |
| 3.6 search_windows 3, ensemble.windows 1 | real | tuning defaults |
| 3.7 families() takes rs[-1] (cli.py:548) | real | separate small fix in cli.py |
| 3.8 autohelix resume refuses after later commits | AutoHelix behaviour | hint in error text / README |
| 3.9 nested Claude Code denies writes | already fixed (sandbox settings, stop on denials, cli.py:277) | - |
| 3.10 model.search cost invisible | real | tuning |
| 3.11 0% gate accepts equality | decision of 2026-12-08 | reopen only if wanted |
| 3.12 STRATEGY order (tuning last) | real | STRATEGY.md after tuning lands |

## Later (epoch 2)

The same interfaces let an agent write a new step as a task-local file and register it, without touching the fixed
stage code. Not planned now.

## Implemented (branch tricks-night, 2026-12-09)

Where the code differs from the plan above:

- **Covariate steps have two kinds** (kit/stages/covariates.py): `ON_DATA` steps work on a series' past and future rows
  before they become TimeSeries (fourier, columns, hold_last, covariate_changes); `ON_TARGET` steps read the
  transformed target (rolling). Fourier terms are built with the known columns so they are scaled with them, as before.
- **Post steps act on each series' combined point forecast** (shape (horizon,)), not on samples; quantiles follow the
  adjusted point forecast by the same shift as before.
- **Guard**: `guard.max_ratio_to_last` (default 3) compares |point forecast| with the last season's largest |value|.
- **"Run until every stage is tried" is a gate, not a stop command** (kit/stage_gate.py, first gate of each branch):
  while a stage is untried, a candidate that does not change that stage's recipe key is rejected and the reason names
  the stage. A try counts once it passed this gate, even if the metric gate rejected it. tsf raises `-n` to at least 7.
  This avoids the stop-command limitation above (stop commands run only after accepted iterations).
- **tune** replaces model.search; Optuna runs without pruning; inner windows by AutoGluon's rule (see "Validation windows").
- Remark 3.1: the passport says per known column `deterministic` or `as_of` (`known_dynamic_kind`). Validation gives
  an as_of column the issue made by the cut from data/vintages.csv, else its value at the cut held flat; inner checks
  (tune, ensemble weights) always hold it flat.
- **Combining** (added later the same day, from the combining shortlist): stages/combine.py, see Interfaces 4 and the
  cards ensemble*.md. Not built: item 17 (diversity features, epoch 2) and BOA.
- **Passport additions**: target_tail_gaps, availability (lag only), vintages.csv, extra_metrics and custom metrics,
  validation.horizon_groups (report only).

## Validation windows (2026-12-10)

**Copied from AutoGluon, on purpose.** Without `validation.cutoffs` in the passport, validate.py takes AutoGluon's
default (`TimeSeriesPredictor._recommend_num_val_windows_auto`, its best_quality preset; read in autogluon master
fa30f56): the last 5 windows for fewer than 20 series, 3 for fewer than 100, else 2, one horizon apart, the last
ending at history_end; fewer when the median series leaves less than max(2h+1, 10) points before the first window.
Code: `metrics.auto_cuts`. The passport sets `cutoffs` only when the request itself fixes the windows.

Why: AutoGluon gives no reason for these numbers, and no source we read derives the number of windows from the noise
of the scores (research notes: FPP3, Petropoulos et al. 2022, Cerqueira et al., fev-bench,
Nixtla, Darts, sktime). Our own rule before this (the use schedule shifted back one cycle, up to 10 windows) was our
invention, cost 2.5-5x more fits per iteration and kept old data. We follow AutoGluon until we have a better rule.
Known cost: a use period with special seasons (Christmas in retail) may be absent from the last windows.
Unlike AutoGluon we refit in every window (their best_quality refits every round(sqrt(windows))).
The inner windows of tune and ensemble weights (inside each validation window) follow the same rule (was 5 and 12).
Consequence: learned combining needs MIN_WINDOWS = 3 windows before the one it is scored on, so with the default
2-3 inner windows it falls back to equal weights; a recipe can still set `ensemble.windows` higher.

