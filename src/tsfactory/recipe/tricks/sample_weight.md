# fit: sample_weight

**What.** Weight training samples by recency: `linear` or `exponential` time decay (models with sample-weight
support: trees, linear regression, torch).

**Use when:** the dynamics drift slowly (prices, a market growing) and recent behaviour matters more, but the whole
history is still useful (unlike `train_length`, which cuts).

**Do not use when:** the yearly pattern comes from old years (holidays): decay weakens it; or the model does not
support it (it is then ignored, and the forecast does not change).

**Default:** null.

**Our evidence:** none yet.

**How to tell it helped:** the most recent windows improve, the holiday windows do not get worse.

**Source:** Darts documentation.
