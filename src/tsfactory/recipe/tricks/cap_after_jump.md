# post step: cap_after_jump

**What.** No extrapolating a jump in the last step.
- `rule: median` (default): the last one-step change is a jump when above k x the median of the earlier non-zero
  changes; the forecast then does not go further in the jump's direction than the last value.
- `rule: sigma` (positive series): the last log change is a jump when above k x the std of the earlier log changes;
  the forecast's log distance from the last value is then capped at k x std x sqrt(step), a k-sigma random-walk band.
  A series that is not positive (or shorter than 4 points) is left unchanged: use rule median there.

**Use when:** series with rare level shifts (a price after a shock, a tariff change) where models extrapolate the
jump.

**Do not use when:**
- daily or hourly data with a strong pattern: large day-to-day changes are normal there, and the cap cuts real
  movements;
- as a step only to try the post stage.

**Default:** `post: [{clip_nonneg: {}}, {cap_after_jump: {k: 3}}]`; `rule: sigma` for prices (moves by percent,
and a capped forecast can still move within the band).

**Our evidence.** favorita (daily, weekly pattern): 5.7% worse (2026-12-08) and 5% worse (2026-12-09), both rejected.

**How to tell it helped:** the windows right after a jump improve; the others do not change.

**Source:** our ideas document.
