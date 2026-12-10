# covariates step: fourier

**What.** sin/cos terms of a period as future covariates: `{period: P (steps, may be fractional), k: pairs}`.

**Use when:**
- a long or second season that lags cannot reach: daily data with a yearly season (365.25), hourly with a weekly
  one (168), weekly with a yearly one (52.18);
- models that take future covariates: trees and linear (with `lags_future_covariates`), neural, AutoARIMA.

**Do not use when:**
- the season is short and lags already cover it (weekly pattern in daily data with lags 1..14);
- Darts ExponentialSmoothing, Theta, naive models (they ignore covariates; StatsForecastModel AutoETS does use them);
- `covariates.future: false` (the terms are future covariates: no effect);
- the season shifts with the calendar (Easter, Ramadan): use a holiday column.

**Default:** `covariates: {steps: [{fourier: {period: 365.25, k: 3}}]}` for daily data; k 2-5.

**Our evidence.** favorita, trees: fourier covariates valid 1.4% better (accepted).

**How to tell it helped:** windows far from the end of the history (the season is what carries them) improve.

**Source:** FPP3 7.4 and 12.1 (Fourier terms, complex seasonality).
