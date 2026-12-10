# target: relative_to

**What.** The model learns y / reference (a covariate: a price, a futures quote, a feedstock cost); the forecast is
multiplied back by the reference's value at the cut (`future: last`; also when the target itself ends earlier) or its
known future values (`future: known`). `log: true` models log(y / reference) instead: the ratio's changes are then
relative (for positive targets). A series is left as it is when the reference is not positive over its history, starts after the target, has fewer
than `min_history` points (default 1), or (`log: true`) when the target itself is not positive.

**Use when:**
- the target moves with a reference and the ratio is steadier than the level: a product price vs its feedstock
  quote, a regional price vs a benchmark, sales vs market size;
- `future: known` only if the reference's future is known as a known column; a futures curve is an estimate:
  if the passport marks it `as_of`, validation holds it flat at each cut.

List it first in `target` (log1p, diff or scaling before it would divide a transformed target by a raw reference),
and keep the reference column in any `columns` step (the run stops if it is dropped).

**Do not use when:**
- the link is loose or lagged (the ratio is as noisy as the target);
- the reference can be zero or negative;
- the reference's value at the cut is stale (it is published late): the anchor is then old.

**Default:** `target: [{relative_to: {column: <ref>, future: last}}]`; `log: true` when the ratio's moves are
relative (a price ratio that swings by percent).

**Our evidence:** none yet.

**How to tell it helped:** compare with the same recipe without it on the series with the largest reference moves;
a ratio that helps cuts errors right after the reference moves.

**Source:** our ideas document (1.1.1); spread / ratio modelling is standard for commodity prices.
