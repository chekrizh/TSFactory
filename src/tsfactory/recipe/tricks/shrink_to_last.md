# post step: shrink_to_last

**What.** `(1 - k) * forecast + k * last value`; k = 0 leaves the forecast, k = 1 is the last value. It is an
ensemble with the naive forecast. `form: geometric` shrinks the relative distance instead, `last^k * forecast^(1 - k)`
(positive series; otherwise the additive form is used).

**Use when:**
- the series is close to a random walk (prices, rates, quotes) and the model drifts away from the last value on the
  first steps;
- the error analysis shows the first horizon third worse than the naive forecast.

**Do not use when:**
- the series has a strong short season (daily data with a weekly pattern): the last value is one day, pulling toward
  it breaks the weekly shape;
- as a step only to try the post stage.

**Default:** `post: [{clip_nonneg: {}}, {shrink_to_last: {k: 0.3}}]`; tune k in 0..1. `form: geometric` for
levels that move by percent (prices across regimes): the same k then pulls a far forecast proportionally.

**Our evidence.** favorita (daily, weekly pattern): 2 tries rejected (2026-12-08); tuned k 7% worse (2026-12-09).

**How to tell it helped:** the first horizon third improves, the later ones do not get worse.

**Source:** our ideas document (1.1.2); FPP3 13.4 (combinations).
