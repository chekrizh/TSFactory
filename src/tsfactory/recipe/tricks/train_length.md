# series: train_length

**What.** Keep only the last N points of each series for training.

**Use when:**
- the data has a regime change (a new market, a policy, a pandemic) and the old part teaches the wrong level;
- very long histories make a model slow and older data adds little.

**Do not use when:**
- the history is short already;
- a yearly season must be learned: keep at least two full years (N >= 2 x 365 daily, 2 x 52 weekly, 2 x 12 monthly).

**Default:** null (all). It also cuts the covariates' history, and the learned ensemble methods and tune then get
fewer inner windows (below 3, the ensemble falls back to equal weights).

**Our evidence.** favorita, ES: train_length 400 0.829 vs all 0.791 (worse); with log1p 1.738.

**How to tell it helped:** the most recent validation windows improve; the ones that need the yearly pattern
(holidays) do not get worse.

**Source:** FPP3 5.10 (time series cross-validation), standard practice.
