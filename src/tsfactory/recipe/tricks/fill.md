# series: fill

**What.** How gaps inside a series are filled (the target's tail gaps never are): `auto` linear interpolation,
`seasonal` the value one season earlier (the rest interpolated), `zero`. It applies to the covariates too, not only
the target.

**Use when:**
- `seasonal`: regular closures or missing days in a series with a strong weekly or daily pattern: a straight line
  over a Sunday gap teaches the model a wrong week;
- `zero`: a gap means nothing happened (no sales recorded = no sales).

**Do not use when:**
- `zero` for missing measurements (a sensor down, a price not published): zeros look like a crash; also when the
  covariates have gaps that are not zeros (a missing price becomes 0);
- `seasonal` on series without a stable season.

**Default:** `auto`.

**Our evidence:** none yet.

**How to tell it helped:** the windows that follow a gap should improve; the others should not change.

**Source:** FPP3 13.9 (missing values).
