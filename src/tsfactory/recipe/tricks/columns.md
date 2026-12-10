# covariates step: columns

**What.** Keep only the named covariates: `{columns: {past: [..], future: [..]}}`. A known column may also be listed
under past; a past column never under future (a `hold_last` column included).

**Use when:** some covariates are noise for this target (a weak driver, a column with many gaps), or an `as_of`
known column (an estimate) is unreliable ahead: list it under past and not under future.

**Do not use when:** you have no reason: dropping a useful driver costs more than keeping a weak one for trees.

**Default:** all covariates.

**Our evidence:** none yet.

**How to tell it helped:** compare with the zero run's "covariates off" line: if all off is better than all on, a subset is worth a try.

**Source:** standard feature selection.
