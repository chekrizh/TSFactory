# covariates: past / future / static on and off

**What.** Which task columns the model sees: past (only history known), future (known ahead), static (per series).

**Use when / not:**
- a model that ignores covariates (Darts ExponentialSmoothing, Theta, FourTheta, the naive models): switching them
  changes nothing; such a step is rejected as "forecast unchanged";
- regression models use them only with `lags_past_covariates` / `lags_future_covariates`;
- StatsForecastModel (AutoARIMA, AutoETS, ...) and Prophet regress on future covariates: a noisy or weak covariate
  can hurt; try them off.
- `covariates.scale: true` (default) scales covariates per series for the model; trees do not need it, but turning it
  off rarely changes them: not a step worth an iteration.

**Default:** past and future on, static off.

**Our evidence.** favorita, statistical: Prophet with covariates off 1.567 vs on 1.615 (3% better). TimesFM-2.5 with them
off: no change (an empty step).

**How to tell it helped:** the zero-run table's "covariates off" line already shows the best model without them.

**Source:** Darts documentation.
