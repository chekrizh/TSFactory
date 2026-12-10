# series: joint_targets

**What.** Several target columns of one id become one multivariate series (if the model supports it).

**Use when:** the targets are tied (units and revenue, sales of substitutes) and the model is multivariate
(TiDE, NHiTS, TFT, trees with several targets).

**Do not use when:** the targets are unrelated, or the model is univariate (it silently fits each target separately: the forecast does not change).

**Default:** false.

**Our evidence:** none yet.

**How to tell it helped:** each target's own error, not only the mean.

**Source:** Darts documentation (multivariate series).
