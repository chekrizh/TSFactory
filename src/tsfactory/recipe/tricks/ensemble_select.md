# ensemble select: screen, islands

**What.** `ensemble: {select: [screen, islands], ...}` drops members before combining, from their errors on the
inner windows (each series scaled by its own seasonal-naive error, all series pooled). Steps run in order.
- `screen` (`{screen: {margin: 0, max_members: 5, duplicate_corr: 0.95}}`): drops members whose error is above the
  best simple baseline's (last value, seasonal naive, drift, mean) times 1 + margin; keeps at most `max_members`, the
  best; prints pairs of members whose errors correlate above `duplicate_corr` (near-duplicates: a recommendation to
  drop one, not a drop). If every member fails, the best one is kept. Margin 0 is a default to revisit, not a measured value.
- `islands` (Kourentzes et al. 2019, "forecast islands"): sorts members by error and cuts at the first jump in error
  larger than Q3 + 1.5 IQR of the jumps: keeps the leading group. Needs 5+ members: with 4 or fewer it never cuts.

**Use when:** many members (4+) of uneven quality, from the zero run or several families; before `mean`, so a weak
member does not drag it.

**Do not use when:** 2-3 members already chosen for a reason; or fewer than 3 inner windows (then nothing is dropped).

**Default:** `ensemble: {models: [...], select: [screen], combine: mean}`.

**Our evidence:** none yet.

**How to tell it helped:** stderr says which members were dropped on all inner windows and why (the walk-forward
check selects again inside each step, silently); the noise check against the same
ensemble without `select`.

**Source:** Kourentzes, Barrow, Petropoulos (2019), Another look at forecast selection and combination: evidence
from forecast pooling; our combining shortlist (items 4, 5).
