# covariates step: hold_last

**What.** A past column becomes a known future column, held flat at its last value (it stays a past covariate too,
and cannot be listed under `columns.future`). Validation holds it at each
window's cut; inner checks too.

**Use when (both):**
1. the column's current level is the best guess of its level over the horizon (a price, rate, quote, stock level:
   slow, close to a random walk);
2. the target reacts to that level within the horizon (demand to price, revenue to an exchange rate, a product
   price to its feedstock price).

**Do not use when:**
- the column's future is planned (a price plan, a promo calendar): that is an ordinary known column;
- the column jumps (daily temperature): flat is worse than nothing.

**Default:** `covariates: {steps: [{hold_last: {columns: [price]}}]}`.

**Our evidence:** none yet (new 09.12; watch: if agents do not use it or it does not help, it moves to epoch 2).

**How to tell it helped:** the first steps of the horizon improve most (the held value is freshest there).

**Source:** our ideas document (1.1.3).
