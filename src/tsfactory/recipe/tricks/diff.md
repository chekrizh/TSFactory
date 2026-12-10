# target: diff

**What.** The model learns y_t - y_(t-d); the forecast is integrated back from the last d values.
`{diff: 1}` removes a trend, `{diff: $season}` a stable seasonal pattern.

**Use when:**
- trees or linear models on series with a trend or a level that moves out of the training range: trees cannot
  predict outside the values they saw, a difference can be extrapolated;
- a stable seasonal pattern with trees: `{diff: $season}`.

**Do not use when:**
- statistical models (ETS, ARIMA, Theta): they model trend and season themselves; a diff on top usually hurts;
- foundation models: they are trained on levels;
- noisy series without a trend: a difference doubles the noise, and integration carries every step's error
  forward (the error grows with the horizon);
- long horizons on a series whose trend may bend: the last trend is carried to the end.

**Default:** `target: [{diff: 1}]`; with log1p: `[{log1p: {}}, {diff: 1}]`.

**Our evidence:** none yet.

**How to tell it helped:** the error by horizon third: a diff that helps lowers the last third most; if the last third
grows while the first falls, the integrated error is accumulating.

**Source:** FPP3 9.1 (differencing); Januschowski et al., Forecasting with trees.
