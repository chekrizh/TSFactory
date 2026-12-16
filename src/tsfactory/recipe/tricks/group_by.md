# series: group_by

**What.** One model per group of series (a static column: store type, region), instead of one model on all.

**Use when:**
- groups behave differently (different seasonality, different reaction to promotions) and each group has enough
  series for a global model;
- one huge group swamps a small one in a single model.

**Do not use when:**
- groups are small (a few series each): a global model's strength is many series;
- local models (statistical): they are fitted per series anyway, group_by changes nothing.

**Default:** null. With an ensemble, learned weights are estimated on all groups pooled: one weighting for all
groups, not one per group.

**Our evidence.** favorita, one model per group: valid 1.28 vs 0.80 with one model on all series, with blow-ups.

**How to tell it helped:** every group's error, not only the average: a gain on the big group and a loss on a
small one is a split that did not pay.

**Source:** M5 accuracy competition: the winning method's LightGBM models were trained per store, and 45 of the top 50 methods trained LightGBM per group of series of the same store, category or department, as published analyses of the competition report.
