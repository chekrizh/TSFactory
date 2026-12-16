# target: log1p

**What.** The model learns log(1 + y); the forecast is mapped back with expm1. The median survives the round trip,
the mean does not (expm1 of a mean log is below the mean).

**Use when** (any of):
- the target is non-negative and its spread grows with its level (a series of 1000s swings by 100s, one of 10s by 1s);
- the effects are multiplicative (a promo adds +20%, not +20 units);
- a global model sees series of very different size (alternative: `mase_scale`, which keeps the original shape).

**Do not use when:**
- a series starts with a long run of zeros (a store not yet open) or has many zeros: the jump from log(1) = 0 to
  log(1000) ~ 7 looks like a steep trend, and expm1 turns any extrapolated trend into an overshoot. Set
  `series.own_start: true` first, or leave log1p out;
- the series is near zero and intermittent (log1p barely changes small counts);
- the target can be negative (the step refuses it).

**Default:** `target: [{log1p: {}}]`; with trees on trending series `[{log1p: {}}, {diff: 1}]` (log first).

**Our evidence.** favorita (daily store transactions, late-opened stores): log1p made validation worse in every family
we tried: foundation 24% worse (2026-12-08) and 58% worse (2026-12-09); ES 0.791 -> 1.203, LightGBM 1.2032 (equal to ES by
coincidence: their per-window errors differ). Cause: late-opened stores (store 42:
actual mean 984, plain ES 985, log1p ES 1376). With own_start, log1p ES 1.203 -> 0.917, still worse than plain 0.791.

**How to tell it helped:** the error analysis's worst series should not be new or small series after the change; a
gain only on the largest series with a loss on small ones is the transform, not the model, at work.

**Source:** FPP3 3.1 (transformations); Januschowski et al., Forecasting with trees (target transforms).
