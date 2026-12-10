# ensemble learned weights (worth considering)

**What.** Weights learned from the members' forecasts on the inner windows (`windows`, default AutoGluon's 5/3/2 by
series count, origins `step` apart), each series scaled by its own seasonal-naive error, all series pooled (global weights). `ensemble: {combine:
...}`:
- `inverse_error` (`shrink: 1`, `discount: null`): weights 1 / error, correlations ignored; `shrink: λ` gives
  λ w + (1 - λ) / N (toward equal); `discount: d` weighs each window's error by d^age (recent windows count more).
- `best`: the member with the lowest error (same `discount`).
- `caruana` (`size: 5`): greedy selection with replacement; weights = how often each member is picked.
- `stacking`: non-negative weights summing to 1, least squares.
- `subset` (`k: 2`): complete subset regressions: least-squares weights on every k-member subset, averaged (the plain
  average of all k-subset means would equal the mean). The weights are unconstrained (no intercept, not summing to
  1): with near-duplicate members they can be large and of opposite sign (+5 / -4); prefer `stacking` then.
- `ewa` (`eta: 2`, `share: 0`): exponentially weighted average over the windows in time order; `share > 0` is fixed
  share (it can switch back to a member that recovers). Each window's losses are divided by that window's mean member
loss, so `eta` is relative. Ten-odd windows cannot check online methods honestly.
- `hedge` (`candidates: [mean, stacking]`, `eta: 2`): weights between whole combiners by their walk-forward losses;
  the mean is always added as a candidate.
- `bias_correction: true | {segments: [[1, 3], [4, 12]], slope: false}`: after combining (segments included),
  the mean error of the walk-forward combinations is removed per segment (`slope: true` fits y = a + b combo); kept
  only if it lowers the loss on later windows.

**Rule:** a learned combination is used only if it beats the members' median walk-forward on the inner windows
(stderr prints both); otherwise the median is used. A window is scored only with 3 earlier windows that ended before
it began; `step` smaller than the horizon makes windows overlap, and overlapping ones are skipped as training, so a
small step needs more windows. Too few: equal weights.

**Use when:** the members differ in quality steadily over the windows (the per-member errors on stderr keep their
order), and there are enough windows: at least 4
(the default gives 5 below 20 series, 3 below 100, else 2; with fewer than 4 it falls back to equal weights, so set
`windows` higher if the history allows). Try after the high-priority options
(ensemble card).

**Do not use when:** few windows or members whose order changes from window to window: learned weights then fit
noise and usually lose to the mean.

**Default:** `ensemble: {models: [...], combine: inverse_error, shrink: 0.5}`.

**Our evidence:** none yet. Earlier runs with `inverse_error` on 1-5 windows picked by noise.

**How to tell it helped:** stderr's walk-forward loss against the median; then the noise check on validation.

**Source:** Bates and Granger (1969); Caruana et al. (2004), Ensemble selection from libraries of models; Elliott,
Gargano, Timmermann (2013), Complete subset regressions; Cesa-Bianchi and Lugosi (2006), Prediction, learning, and
games (EWA, fixed share, hedge); our combining shortlist (items 8-13, 16, 18, 19).
