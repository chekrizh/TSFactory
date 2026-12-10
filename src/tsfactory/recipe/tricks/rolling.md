# covariates step: rolling

**What.** Window statistics of the (transformed) target as extra past covariates: `{function: mean, window: 7}`.

**Use when:** global trees on noisy series: a rolling mean / std gives a smoothed level and volatility that single
lags do not. Needs `lags_past_covariates` and `output_chunk_length: $horizon`.

**Do not use when:** local or foundation models; or the lags already include the window (a mean of lags 1..7 is
something trees can build).

**Default:** `covariates: {steps: [{rolling: [{function: mean, window: 7}, {function: std, window: 28}]}]}` for daily
data. Needs `covariates.past` on (the default).

**Our evidence:** none yet.

**How to tell it helped:** fewer large errors on volatile series (worst-series list).

**Source:** M5 winners (rolling features); Januschowski et al., Forecasting with trees.
