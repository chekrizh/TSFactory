# ensemble: combine several models

**What.** `ensemble: {models: [...], combine: ...}` combines the members' point forecasts into one; post steps and
the guard then apply to the combination. Options, in the order to consider them:

High priority (the default arsenal):
- `combine: mean` (the default): equal weights. Keeps totals unbiased when members are unbiased; the most robust
  choice in the literature.
- `combine: median`: one breaking member does not drag it. Needs 3+ members (with 2 it equals the mean).
- `combine: trimmed` (`trim: 0.2`, the share cut at each end per point, rounded down; `winsorize: true` clips
  instead of dropping): between mean and median, one knob. With trim 0.2 it needs 5+ members to cut anything; for
  3-4 members use `trim: 0.34` (one each end).
- `select: [screen]`, `select: [islands]`: drop members before combining (card ensemble_select).
- `by_horizon`, `by_calendar`: another combination per step range or per calendar bag (card ensemble_segments).
- `quantiles: median`: quantile forecasts combined per level (card ensemble_quantiles).

Worth considering (card ensemble_learned): weights learned on the inner windows (inverse error, greedy selection,
stacking, subset regressions, online weights, hedge between combiners) and bias correction.

**Use when:**
- you have 2-5 members that are each not much worse than the best and that err differently (different families of
  ideas: a tree model and a linear one; models with different context or loss). How much worse is still useful is a
  rule of thumb (about 10%), not something we measured: `select: [screen]` makes the cut on data;
- `weights: [..]`: only for a reason you can state (one member is known to be better), not tuned by hand on
  validation scores.

**Do not use when:**
- members are near copies (the same model with small parameter changes): their errors coincide, the mean adds
  nothing (`screen` prints near-duplicates);
- a member is much worse than the others: it drags the mean (drop it, `screen`, or median);
- you are reshuffling members and weights for small changes: the night run spent 6 of 7 iterations on that, all
  within noise.

**Default:** `ensemble: {models: [<member spec>, <member spec>, <member spec>], combine: mean}`.

**Rules the code keeps:** anything learned is used only if it beats the median of the members walk-forward on the
inner windows (fitted on the windows that ended before each, scored on it; `beat_median: false` turns that off). A
window is scored only with 3 earlier windows to learn from, so learned methods need 4+ inner windows (more when
`step` makes them overlap); with fewer they fall back to equal weights. Learned weights are global: estimated on all series (and
all `group_by` groups) pooled, then applied to each series.

**Our evidence** (night run 2026-12-08/09, analysis-foundation-trees.md, analysis-foundation-statistical.md,
behaviour.md). favorita trees: mean of LightGBM + LightGBM-l1 + CatBoost valid 4% better, a 4th short-lag LightGBM 3%
more, test 1.527 -> 1.213 (21% better; diverse members). favorita foundation: 6 of 7 iterations on ensemble variants
within noise of the first ensemble. favorita statistical: mean of ES + AutoETS + MSTL accepted; two earlier mean
variants 2.1% and 1.6% worse.

**How to tell it helped:** the noise check: "within noise" is not a gain; and the per-window scores: a combination
that helps wins in most windows, not only one.

**Source:** FPP3 13.4 (forecast combinations); Petropoulos et al., Forecasting: theory and practice (combinations);
our combining shortlist.
