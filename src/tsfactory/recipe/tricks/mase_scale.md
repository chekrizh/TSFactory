# target: mase_scale (and Darts Scaler / BoxCox)

**What.** `{mase_scale: {}}` divides each series by its seasonal-naive mean absolute change and multiplies the
forecast back. Every series then weighs the same in a global model's loss, as it does in MASE. `{darts: {class:
Scaler}}` scales each series to 0..1; `{darts: {class: BoxCox, params: {lmbda: 0.5}}}` is a milder log.

**Use when:**
- a global model (trees, neural) on series of very different size: without scaling the loss is dominated by the
  largest series, while MASE weighs all equally;
- torch models: they need inputs of order 1 (Scaler);
- BoxCox 0.5: the spread grows with the level, but log1p is too strong (overshoots, see the log1p card).

**Do not use when:**
- local models (statistical, naive): each series is fitted alone, scaling changes nothing but numerics;
- foundation models: they normalize their input themselves;
- the metric weighs series by size (WAPE, RMSE on totals): then the big series should dominate.

**Default:** `target: [{mase_scale: {}}]` for global trees with MASE.

**Our evidence:** trees branch A on favorita tried mase_scale without a gain; not analyzed further.

**How to tell it helped:** the worst-series list should shift from small series to a mix.

**Source:** Januschowski et al., Forecasting with trees (scaling for global models); M5 findings (global models).
