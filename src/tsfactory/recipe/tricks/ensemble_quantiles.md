# ensemble quantiles

**What.** How the members' quantile forecasts combine (quantile metrics: WQL, SQL); the point forecast is combined
separately (`combine`); every option below is centred on the final point forecast (after post steps), so the
quantiles move with it. `ensemble: {quantiles: ...}`:
- `pool` (code default): all members' samples pooled, shifted to the combined point forecast. Members that disagree
  widen it.
- `median`: each level's member quantiles, the median across members, then sorted across levels (no crossing).
- `mean` (Vincentization): the same with the mean: the average member's spread.
- `{trimmed: {trim: 1, side: exterior}}`: per level drop the `trim` most extreme member quantiles (exterior: lower
  ones for low levels, upper ones for high levels: narrower) or the most central (interior: wider), mean of the rest.
- `pool_adjusted`: the pooled samples' shape, its spread scaled so its 10-90% width equals the members' mean width
  (disagreeing members no longer widen it).
Only members with a part in the point combination are combined (after `select`, non-zero weight, segment members);
when a learned combine lost to the median, that is all members. `pool`, `pool_adjusted`: a member with fewer samples
(a local model gives 1) counts less in the pool; `median` / `mean` / `trimmed` give a 1-sample member zero width.

**Use when:** the metric is WQL or SQL, or quantile forecasts are delivered. `median` first: robust to one member with a
broken spread. `trimmed interior` or `pool` when intervals come out too narrow (actuals often outside), `exterior`
when too wide.

**Do not use when:** the metric scores the point forecast only (no effect on it).

**Default:** `ensemble: {models: [...], combine: median, quantiles: median}`.

**Our evidence:** none yet.

**How to tell it helped:** the WQL or SQL on validation; the actuals' share below each quantile level (calibration).

**Source:** Lichtendahl, Grushka-Cockayne, Winkler (2013), Is it better to average probabilities or quantiles?;
Park and Budescu (2015) on trimming; our combining shortlist (items 1, 14, 15).
