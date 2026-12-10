# post step: clip_nonneg

**What.** Clips the forecast at 0 for series whose history is non-negative. The default post step.

**Use when:** always for counts, sales, volumes (it never makes MASE worse on such series).

**Do not use when:** the target can be negative (it then does nothing anyway).

**Default:** `post: [{clip_nonneg: {}}]`. A recipe with its own `post` list replaces the default: list clip_nonneg
in it too (`post: [{clip_nonneg: {}}, {shrink_to_last: {k: 0.3}}]`).

**Source:** our kit.
