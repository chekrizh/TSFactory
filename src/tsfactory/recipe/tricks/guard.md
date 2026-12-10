# guard: max_ratio_to_last

**What.** Always on. A member forecast or the final forecast that is NaN, inf or explosive (a point forecast above
`max_ratio_to_last` x the last season's largest |value|) is replaced by the fallback forecast (seasonal naive);
methods.csv says where. `guard: {max_ratio_to_last: 3}`.

**Use when (to change it):** the task expects real jumps beyond 3x the last season (a launch ramp-up, a price spike
in a crisis): raise it (5, 10) so real forecasts are not replaced; `null` turns the explosive check off (NaN and inf
are still replaced).

**Do not use when:** to hide a model that blows up: a model the guard replaces often is the wrong model.

**Default:** `guard: {max_ratio_to_last: 3}`.

**Our evidence:** none yet.

**How to tell it helped:** methods.csv: fewer "fallback: guard: explosive" rows, and the series that had them do not
get worse.

**Source:** our kit.
