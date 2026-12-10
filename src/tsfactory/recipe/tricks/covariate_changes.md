# covariates step: covariate_changes

**What.** New covariates from a column: its changes over `steps` (c_t - c_(t-s); `log: true`: log(c_t / c_(t-s)),
relative moves; a column that is not positive gets plain changes) and, optionally, its deviation from its mean so far (`deviation_from_mean:
true`) or over the last N steps (`N`). Only values up to each step are used, never later ones. Each new column goes
where the column goes (past or future), so it needs that kind of covariates on.

**Use when:** the target reacts to a change, not to a level: demand jumps after a price cut and settles back
(elasticity), orders react to a rate move.

**Do not use when:** the column is noisy (its changes are noise); or the target follows the level (then the column
itself is enough).

**Default:** `covariates: {steps: [{covariate_changes: {columns: [price], steps: [1, 4]}}]}`; `log: true` for prices and rates (a move of
1 means different things at 10 and at 100); `deviation_from_mean: 52` (weekly data: a year) when the target reacts to
a column being far from its usual level.

**Our evidence:** none yet.

**How to tell it helped:** windows right after a change in that column improve.

**Source:** standard price-elasticity features.
