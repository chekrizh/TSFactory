# series: own_start

**What.** Each series starts at its first non-zero value; zeros before it are dropped (a store not yet open, a product
not yet launched). A series of only zeros is kept.

**Use when:**
- series start at different dates and the data pads the early part with zeros;
- before log1p on such data (see the log1p card).

**Do not use when:**
- the leading zeros are real demand (a seasonal product off season, a stock-out): dropping them hides a pattern;
- most series start together: nothing to gain, and short series lose history some models need.

**Default:** false; to switch on: `series: {own_start: true}`.

**Our evidence.** favorita: with log1p it fixed the overshoot on late-opened stores (log1p ES 1.203 -> 0.917), but
plain ES got worse with it (0.791 -> 0.904), so it is an option, off by default.

**How to tell it helped:** methods.csv: fewer fallbacks and no overshoot on the series that start late.

**Source:** our internal runs on favorita, 2026-12-08/09 (not published).
