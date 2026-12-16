# tune

**What.** Searches recipe values (grid or optuna) by the whole recipe's error on the last `windows` horizons of each
forecast window's past, then forecasts with the best values. It never sees the validation windows.

**Use when:** the last stage, on the leader, for 1-3 parameters you have a reason to tune (a key hyperparameter, k of
shrink_to_last), after checking the time (`validate.py --windows 1`).

**Do not use when:**
- many parameters at once (time grows as candidates x windows x one fit, per validation window; with a learned
  ensemble each candidate also fits every member on its own inner windows, its inner fits per member);
- a choice that hardly matters (mean vs median): it costs time and stays within noise.

**Note:** tune picks on inner windows, validation judges on others; they can disagree, so a tuned recipe may score
worse on validation than the untuned one.

**Default:** `tune: {method: grid, space: {model.params.num_leaves: [15, 31, 63]}, windows: null}` (null: AutoGluon's 5/3/2 by series count, as
the validation windows). `step: 1` (origins
one step apart instead of one horizon) gives more windows on a short history, at the cost of more fits; the windows
then overlap, so they are less independent than their count suggests.

**Our evidence.** favorita: tune mean vs median 0.4% (2026-12-08, within noise); shrink_to_last k tuned 7% worse (2026-12-09); statistical tune
once accepted, flat.

**How to tell it helped:** the noise check against the untuned recipe.

**Source:** FPP3 5.10 (time series cross-validation).
