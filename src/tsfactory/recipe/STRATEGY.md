# STRATEGY: in which order to try things in your branch

(For a family branch. The free branch, free-par, and the ensemble branch have no stages and no stage gate: their
goals say what they may change; the noise rule (6) holds for it too. It scores its variants with the `score` tool and
`{"folder": "<folder>"}`.)

The pipeline output after each iteration shows the simple baselines, a noise check against the last accepted
iteration, and a short error analysis. Read it before each decision.
The validation windows (by default the last 13) are scored only in AutoHelix's checks after the iteration
(`validate.py` refuses otherwise). Within an iteration you may score variants on the inner windows (by default the last
5, 3 or 2 by series count: the last of the validation windows, so a variant that wins there may still lose on the
others) with the `score` tool (mcp__tsf__score): `{"recipe": "recipes/<family>.yaml", "deadline_s": 600}`
(it runs outside your sandbox, as the checks do; one try at a time; `python kit/validate.py` is refused in your
shell). Set `deadline_s` from what the try runs and the earlier tries' times the tool lists: a try past it is stopped,
and the answer says what it used (CPU time, GPU load, any wait for a GPU slot); a fine-tuning or a new heavy model
first with `"windows": 1` and a deadline you can afford to lose. Keep one change per iteration and judge it by the next pipeline output. Add `"windows": 1` for timing and smoke
tests (the last inner window only). Without the tool (Codex, OpenCode): `RECIPE=recipes/<family>.yaml python
kit/validate.py --inner`, `--inner --windows 1` for timing.

The recipe has five stages (MENU.md): target, covariates, combine (ensemble), post, tune. Try them in this order;
each stage gets at least one attempt before the next (the stage gate rejects a candidate that skips the next untried
stage; once every stage was tried, anything goes). These are precedence rules, assembled by us from the sources
named; the sources give rules, not a ready recipe.

1. **Start from the zero-run table** (zero/<family>/RESULTS.md): which models lead, how far they are from the best
   simple baseline, how much their scores spread over windows, and whether the covariates help (the table's
   "covariates off" line: the best model without them; the "calendar off" line: the best model without the
   calendar encoders the zero run starts with; the "level off" line: the best tree without level_scale, MENU.md). A model close to the leader may be worth a try too; the table's "near tie" line names the leaders whose order is within noise.
2. **Target and covariates, 2-3 steps, before hyperparameters.** Target steps (log1p, diff, mase_scale), covariates
   and their lags, covariate steps (rolling, fourier), group_by. (Januschowski et al., Forecasting with trees, 2.2-2.3)
3. **Combine models of the family.** A simple mean before weighted schemes. (FPP3 13.4)
4. **Forecast adjustment** (post steps), if the error analysis shows a systematic problem (bias, explosive tails).
5. **Tune last, as its own step**, only for the leader: `tune` over a few values of its key parameters, on several
   windows; check the time first (the `score` tool with `"windows": 1` prints the estimate).
6. **Noise.** A change the noise check calls "within noise" is not an improvement, even if the score went down.
