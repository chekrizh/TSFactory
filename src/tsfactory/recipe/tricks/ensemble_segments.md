# ensemble by_horizon, by_calendar

**What.** Another combination on part of the forecast:
- `by_horizon: [{steps: [1, 3], combine: best, members: [0, 1]}, {steps: [4, 12], combine: mean}]`: per range of
  forecast steps (1-based); a learned combine there learns from that range's error only; `members` (indexes into
  `models`) restricts the range to some members.
- `by_calendar: {by: dayofweek, bags: [[5, 6], [0, 1, 2, 3, 4]], combine: inverse_error}`: per calendar bag of the
  forecast step's timestamp (`by`: any pandas date field: dayofweek, month, hour, ...); each bag learns from the inner
  windows' steps that fall in it.
The whole-horizon `combine` applies where no segment does; calendar bags are applied after step ranges and win
where both cover a step. Fixed `weights` are not used inside segments. A segment with a learned combine or its own
`members` list must beat the median of all members walk-forward on its cells, else the median is used there.

**Use when:** the error analysis shows members leading on different parts: a model good on the first steps, another
on the far ones (monthly prices: month 1 vs months 4-12); a model good on weekdays, another on weekends.

**Do not use when:** the members' errors by step or by day are about the same (the segments then fit noise); or
too few inner windows (learned combines fall back to equal weights).

**Default:** `ensemble: {models: [...], combine: mean, by_horizon: [{steps: [1, 1], combine: best}]}`.

**Our evidence:** none yet.

**How to tell it helped:** the report's horizon groups (`validation.horizon_groups` in the passport) improve where
the segment is, without losing elsewhere.

**Source:** our combining shortlist (items 6, 7); our ideas document (1.2.1).
