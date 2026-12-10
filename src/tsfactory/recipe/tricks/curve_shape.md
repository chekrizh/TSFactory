# post step: curve_shape

**What.** Uses a known covariate's future curve on the first `steps` of the forecast (all by default).
- `form: overlay` (default): keeps the model's level and adds the curve's shape,
  `forecast_t * (column_t / column_1)^weight` (column_1: the curve at the first forecast step). The first step is
  unchanged.
- `form: blend`: mixes in the curve scaled to the last value, `(1 - weight) * forecast + weight * last * column_t /
  column_last` (column_last: the curve at the target's last observed step): it also moves the level.
A curve that is not positive (overlay) or shorter than the horizon leaves the forecast unchanged.

**Use when:** a known future curve of a related value carries the shape of the target's next steps (a futures curve
for a spot price, a production plan for output).

**Do not use when:**
- the column is not tightly tied to the target, or its future is an unreliable estimate;
- the column is `as_of` (a futures curve is an estimate) and the task has no data/vintages.csv: validation and inner
  checks hold it flat at each cut, a flat curve makes overlay do nothing, and tuning `weight` measures nothing. It
  shows its effect only on a `deterministic` column (a plan) or an `as_of` column with vintages.

**Default:** `post: [{clip_nonneg: {}}, {curve_shape: {column: futures, weight: 1}}]` (overlay); choose weight in
0..1 by tune when there are enough inner windows, else 0 or 1 from the error analysis. `blend` only when the curve's
level is itself a better guess than the model's.

**Our evidence:** none yet.

**How to tell it helped:** the first `steps` improve; the rest is unchanged by construction.

**Source:** our ideas document.
