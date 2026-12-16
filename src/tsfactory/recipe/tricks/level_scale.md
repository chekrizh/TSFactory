# target: level_scale

**What.** `{level_scale: {window: N}}` divides each series by the mean of its last N values before the cut (the end
of the history the forecast starts from; default N = horizon) and multiplies the forecast back. A global model then
learns the shape of the next steps relative to the current level, and the level comes from each series itself.
A series whose level is ~0, not positive or all missing over the window is left as it is.

**Use when:**
- a global model (trees, neural) on series of very different size whose level drifts (growth, store openings), so
  the recent level says more than the whole-history scale mase_scale uses.

**Do not use when:**
- local models or foundation models (they normalize their input themselves);
- series with many zeros or near-zero recent values (they are left unscaled, the mix may confuse the model).

**Default:** `target: [{level_scale: {window: $horizon}}]` for global trees: the zero run starts trees with it (fev-bench tasks, 2026-12-11: rohlik -3.4%, favorita -0.9%, a single series
unchanged).

**Our evidence:** none yet.

**How to tell it helped:** the score of large and small series should both move; check the worst-series list.

**Source:** Januschowski et al., Forecasting with trees (scaling for global models); the per-window mean scaling of
DeepAR (Salinas et al., 2020).
