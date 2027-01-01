# How a run and a recipe are built

This page describes what `tsf train` does, in order, and the stages every forecast of a recipe goes through. The code
is the reference: `src/tsfactory/cli.py` (the run), `src/tsfactory/recipe/` (the kit, copied into each task as
`kit/`). What the stages hand over is in `src/tsfactory/CONTRACTS.md`.

## The order of a run

1. **Prep** (`tsf prep`): an agent writes `prep.py` and `PREP.md` from `REQUEST.md` and `raw/`. `prep.py` builds
   `data/` (history, known future, static attributes, the passport `task.json`), and `kit/check_passport.py` must
   accept it before training starts.
2. **Zero run** (`kit/zero_run.py`, once per family, no agent): every model of the family in `kit/zero_models.yaml`
   runs with library defaults on the validation windows. On top of the defaults, tree, foundation and neural models
   that take future covariates get calendar covariates (the datetime attributes the frequency holds); trees also get
   covariate lags, static covariates when there are any, and the target step `level_scale`; neural models get a
   scaled target. `zero/<family>/RESULTS.md` lists every model's score, and also the best model with the covariates
   off, with the calendar off, and the best tree with `level_scale` off. The best model becomes
   `recipes/<family>.yaml`, the start of the family branch. `tsf train --zero-only` stops here.
3. **Family branches** (one AutoHelix run per family: foundation, trees, neural, statistical): an agent edits only
   `recipes/<family>.yaml`. A family's branch starts as soon as its own zero run is done, while the other families'
   zero runs go on. One after another, or at once with `--parallel`. Each run lands manually and its accepted code
   is merged into the task's branch when it ends.
4. **Free branch** free-par (beside the family branches, once every zero run is done; off with `--no-free` or `--family`): an agent may change
   anything in `free_par/`, which starts as the best zero-run model of any family run through the kit. It has no
   recipe menu and no stage order.
5. **Pool** (`kit/pool.py`, no agent): every scored forecast (each zero-run model, each branch attempt, accepted or
   not, free-par's included) is a member. A greedy ensemble (Caruana et al. 2004) picks at most 5 distinct members
   with weights in tenths. Attempts whose forecasts moved less than `metrics.MOVE_MIN` from an earlier member's count
   as the same member. Writes `recipes/pool.yaml`, `pool/members/`, `pool/pool.json`, `pool/POOL.md` and `pool/pool.pool.csv`
   (the blend's validation forecasts, in validate.py's pool.csv format).
6. **D-wabi-TSF** (`kit/dwabi_tsf.py`, no agent): the weighted median of the pretrained models the zero run scored, a port of
   [D-wabi](https://github.com/AbishekSriramulu/dwabi)'s point rule. Writes `recipes/dwabi_tsf.yaml`, `pool/dwabi_tsf.json` and `pool/dwabi_tsf.pool.csv`.
   The factory's version of D-wabi: its rule, our roster of seven with weights free for commercial use (T0, ci-proto,
   Simons, TiRex-2, TimesFM-2.5, Chronos-3, Toto-2; D-wabi's has Timestral, TimesFM-3 and Chronos-2).
7. **Ensemble branch** (off with `--no-ensemble` or `--family`): `recipes/ensemble.yaml` starts as the better of the
   two blends, by their leave-one-window-out score, and an agent improves the combination only: members, weights,
   mean or median, per step range. No new models.
8. **Report** (`tsf report`): the champion is the lowest validation score among each family's result (its branch if
   the branch improved on the zero run, else the zero run's best), the free branch's best accepted step, and the
   ensemble branch (its best accepted step, else the better blend's leave-one-window-out score). It is accepted only
   if it beats the best simple baseline. `champion/` gets its recipe (with blend members) or the free branch's folder;
   `RESULT.md` says where it came from.
9. **Error analysis** (`tsf errors`; also after `tsf report` and in `tsf batch`; settings.yaml `error_analysis`): for
   each champion (each family's result, the free branches' best accepted step, the ensemble branch's result, the final
   champion) its own validation forecasts go into `errors/<champion>/pool.csv` (the pool's or D-wabi-TSF's blend: the
   pool.csv its script wrote, `pool/pool.pool.csv`, `pool/dwabi_tsf.pool.csv`; a task trained before: the scripts once
   more, kept only if the blend comes out the same; a simple baseline: validated once); code runs the pinned skill's report (`fea_report.py`, `src/tsfactory/FEA_VERSION`) with the history and the
   stated score, which must reproduce. One analyst agent per champion (`autohelix/error-analyst-<champion>/`, one after
   another, or at once with `--parallel` as the branches; runs no model) writes ANALYSIS.md, zones.csv and forms.json there; code checks them (one retry with the check's text). A
   summary agent sorts the accepted zones into common errors and each champion's own (`errors/summary.json`, checked:
   no zone lost); code builds `errors/ERRORS.md` and `errors/hypotheses.json` from it, copying every number (hypotheses.json
   also keeps the forms of analyses not accepted, marked `not_accepted` with the reason, and is checked by code).

### One step of a branch

Each AutoHelix iteration is one agent step, then checks. Before each step the agent reads:

- the attempts table (`kit/attempts.py`, `output/attempts.md`): every attempt of this branch over all its runs, with
  idea, score, decision and the agent's own verdict;
- the knowledge file (`output/knowledge.md`): the steps every branch of the task kept;
- the pipeline output (`kit/run_pipeline.sh` → `kit/validate.py`): score, simple baselines, noise check, error
  analysis.

The agent may score its own variants on inner windows (`validate.py --inner`; by default the last 5/3/2, the last of
the validation windows); the full set of validation windows is scored only by the checks. A step is kept when it passes, in
order:

1. the stage gate (`kit/stage_gate.py`, family branches only): while a recipe stage is untried, the step must change
   that stage's recipe key (see below). A step the metric gate rejects on its score still counts as tried. This is why
   a family branch gets at least 7 iterations (five stages + 2);
2. the recipe check (`kit/test_train.py`): the recipe is valid for its branch and forecasts one window (a free
   branch: its script runs); its time limit only catches a hang;
3. `forecast_changed`: the forecasts moved by more than `metrics.MOVE_MIN` (in MASE units) from the last kept step's;
4. `valid_score`: at least 0.5% better than the last kept step (at the start: the zero run's best).

The branch stops at `-n` iterations, `--time`, `--cost`, or once the score reaches `--target-score`.

## The five stages of a recipe

`kit/forecast.py` runs the same stages for every forecast of a recipe. A trick is a small named function inside one
stage, and the recipe lists the steps of each stage in order. Each option has a card in `kit/tricks/` (when to use it,
when not, a default, evidence), and `kit/MENU.md` lists them.

| # | Stage | Where | Question it answers | Steps |
|---|---|---|---|---|
| 1 | Data preparation | prep.py, passport, check_passport.py | What is known, and as of which date? | fill, history_end, validation windows, own end per series (target_tail_gaps), known_dynamic_kind, availability, vintages.csv |
| 2 | Target transform | stages/target.py | What does the model learn? | log1p, diff, mase_scale, level_scale, relative_to, any Darts transformer (`darts`) |
| 3 | Covariates | stages/covariates.py | Which columns does the model see, past and future? | past/future/static on-off, scale, fourier, rolling, columns, hold_last, covariate_changes |
| 4 | Combining models | stages/combine.py | How are several models brought together? | ensemble: mean, median, trimmed, select, by_horizon, by_calendar, learned weights, bias correction, quantile combination |
| 5 | Forecast adjustment | stages/post.py | What is done to a finished forecast? | clip_nonneg (the default), shrink_to_last, curve_shape, cap_after_jump |

Grouping (`series.group_by`, `series.joint_targets`) decides which series are trained together.

Three more mechanisms sit outside the five stages:

- **Guard** (always on, not a recipe option): every member forecast and the final forecast are checked. NaN, inf or
  an explosive value (beyond `guard.max_ratio_to_last` times the last season's largest |value|, default 3) is
  replaced by the fallback forecast (seasonal naive) and recorded in `methods.csv`.
- **Tuning** (`tune`): grid or Optuna over any recipe path.
- **Validation report** (validate.py, set by the passport, not the recipe): baselines and extra report metrics. The
  agent sees them and cannot change them.

The stage gate counts these recipe keys, in this order: `target`, `covariates`, `ensemble` (combine), `post`, `tune`.
`kit/STRATEGY.md` gives the agent the same order.

This is the common shape of forecasting libraries (sktime's `TransformedTargetForecaster`, mlforecast's
`target_transforms`, Darts' invertible `DataTransformer` and `Pipeline`); TSFactory copies the shape and stays on
Darts.

### Interfaces

Each stage keeps a registry `{name: function}` in its own module under `kit/stages/`. An unknown name stops with the
list of known names.

1. **Data preparation** is not code in forecast.py: it is passport fields that prep.py fills and check_passport.py
   checks. validate.py and forecast_new.py build each window from them (for example, `future.csv` gets the vintage
   known at the cut, not the actual value).
2. **Target transform** step: a forward and an inverse function. Steps run in recipe order, the inverse in reverse
   order. `relative_to` reads its reference column from the unit's covariates, and its inverse multiplies by the
   reference on the horizon (last value or known future).
3. **Covariates** steps have two kinds: `ON_DATA` steps work on a series' past and future rows before they become
   Darts TimeSeries (fourier, columns, hold_last, covariate_changes); `ON_TARGET` steps read the transformed target
   (rolling). Fourier terms are built with the known columns, so they are scaled with them.
4. **Combining models**: `ensemble.models` is a list of member specs. Each member also forecasts the last inner
   windows of the history; these forecasts are the member store. `combine` names one method; `select`, `by_horizon`,
   `by_calendar`, `quantiles` and `bias_correction` add to it. Anything learned from the store is used only if it
   beats the members' median walk-forward, and needs at least 3 windows before the one it is scored on
   (`combine.MIN_WINDOWS`); with fewer it falls back to equal weights.
5. **Forecast adjustment** step: acts on each series' combined point forecast (shape (horizon,)), with access to the
   history and the known future. Quantiles follow the adjusted point forecast by the same shift.

A recipe can also be a `blend:` of whole recipes or scripts (MENU.md, "blend"): that is what the pool, D-wabi-TSF and the
ensemble branch write. A family branch does not write one.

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

The base of every recipe, with each key's default, is `kit/train_config.yaml`.

### Tuning

- **Method:** `grid` (all combinations) or `optuna` (TPE sampler, `n_trials`, `timeout`, `seed`; no pruning).
- **Search space:** any recipe path, so k in shrink_to_last, the weight in curve_shape and LightGBM `num_leaves` are
  tuned the same way.
- **Scoring:** the whole recipe on rolling windows inside the forecast window's past. Validation windows are never
  used for tuning. `validate.py --windows 1` prints an estimate of the tuning time.

## Validation windows

One place chooses them: `kit/validation_windows.py`, set by the `validation` section of the task's settings.yaml
(each key explained there). Two sets:
- the checks' windows (the checks after each iteration, the noise check, the zero run, the champion, the pool's
  weights): by default the last 13, one horizon apart, the last ending at history_end;
- the agent's windows (`validate.py --inner`, the `score` tool): by default AutoGluon's count
  (`TimeSeriesPredictor._recommend_num_val_windows_auto`, best_quality: 5 for fewer than 20 series, 3 for fewer than
  100, else 2), the last ones, so the last of the checks' windows.
Fewer windows when the median series leaves less than max(2h+1, 10) points before the first one; validate.py, the
passport check and `tsf status` say so. Other schemes: spread over the last year, all windows, your own function;
the step between windows, decaying weights and excluded periods are settings too. The passport sets `cutoffs` only
when the request itself fixes the windows; they replace the checks' windows. `windows: auto` for both sets gives
TSFactory 0.3's checks windows (the agent's were then as many, right before them: scheme before_checks).

Why 13 (our internal study, 2026-12-15, not published): on 12 fev tasks (hourly to quarterly), with every model refit at every
cut, the last 13 windows ordered the models as their future did more often than AutoGluon's 5/3/2: rank correlation
0.83 against 0.79 for a model used over many horizons, and the picked model lost 10.1% against 12.1% to the best on
the next horizon. 13 last windows and 13 spread over the last year did equally well; 20 slightly better at higher cost.
The checks cost 13 window fits per step instead of 2-5; the agent's tries cost as before. Unlike AutoGluon, every
window refits the model.

The inner windows of tuning and of learned ensemble weights (inside each validation window) follow the same rule, so
with the default 2-3 inner windows learned combining falls back to equal weights; a recipe can set
`ensemble.windows` higher.
