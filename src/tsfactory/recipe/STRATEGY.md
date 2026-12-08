# STRATEGY: in which order to try things in your branch

The pipeline output after each iteration shows the simple baselines, a noise check against the last accepted
iteration, and a short error analysis. Read it before each decision.
You do not score variants yourself: the full validation runs only in AutoHelix's checks after the iteration
(`validate.py` refuses otherwise), so these windows stay a check, not a tuning set. Make one change per iteration and
judge it by the next pipeline output. `RECIPE=recipes/<family>.yaml python kit/validate.py --windows 1` is for timing and smoke tests only.

These are precedence rules, assembled by us from the sources named; the sources give rules, not a ready recipe.

1. **Start from the zero-run table** (zero/<family>/RESULTS.md): which models lead, how far they are from the best
   simple baseline, how much their scores spread over windows. A model close to the leader may be worth a try too.
2. **Features and preprocessing before hyperparameters.** Covariates and their lags, log1p, diff, mase_scale, rolling
   features, fourier terms, group_by. (Januschowski et al., Forecasting with trees, 2.2-2.3)
3. **Combine models of the family.** A simple mean before weighted schemes. (FPP3 13.4)
4. **Tune hyperparameters last**, only for the leader, with `model.search` over several windows.
5. **Noise.** A change the noise check calls "within noise" is not an improvement, even if the score went down.
