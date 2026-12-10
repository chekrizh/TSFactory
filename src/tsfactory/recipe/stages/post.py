"""Stage 5, forecast adjustment: what is done to a finished forecast. Recipe key `post`, a list of steps run in order on
each series' combined point forecast; quantiles follow the adjusted point forecast.
A step is `apply(point, hist, spec, ctx) -> point`: point has shape (horizon,), hist is the target's history on the
original scale (None without history)."""
import numpy as np


def clip_nonneg(point, hist, spec, ctx):
    """Clip at 0 for series whose history is non-negative (MASE never gets worse when such a target is clipped)."""
    return np.maximum(point, 0) if hist is not None and hist.min() >= 0 else point


def shrink_to_last(point, hist, spec, ctx):
    """{k, form}: k = 0 leaves the forecast, k = 1 is the last value (tune k). form: additive (default),
    (1 - k) * forecast + k * last; or geometric, last^k * forecast^(1 - k), i.e. last * (forecast / last)^(1 - k): the
    relative distance shrinks, for positive series of changing level (prices); not positive: additive."""
    if hist is None:
        return point
    k, last = float(spec["k"]), hist[-1, 0]
    if spec.get("form") == "geometric" and last > 0 and (point > 0).all():
        return last ** k * point ** (1 - k)
    return (1 - k) * point + k * last


def curve_shape(point, hist, spec, ctx):
    """{column, steps, weight, form}: the shape of a known covariate's future curve (a futures curve, a plan) on the
    first `steps` forecast steps (all by default). form: overlay (default) keeps the model's level and adds the curve's
    shape, forecast_t * (column_t / column_1)^weight (column_1: the curve at the first forecast step); blend replaces
    the level, (1 - weight) * forecast + weight * last * column_t / column_last (column_last: the curve at the cut)."""
    u, col = ctx["unit"], spec["column"]
    fut = u["future"]
    if hist is None or fut is None or col not in fut.components:
        raise SystemExit(f"recipe: post step curve_shape: {col!r} is not a known covariate")
    v = fut[col].values()[:, 0]
    i_last = fut.get_index_at_point(u["y"].end_time())  # by time: the covariate may start before the target
    last, curve = v[i_last], v[i_last + 1 + u["gap"]:i_last + 1 + u["gap"] + len(point)]
    w, n = float(spec.get("weight", 1.0)), int(spec.get("steps") or len(point))
    out = point.copy()
    if spec.get("form", "overlay") == "overlay":
        if len(curve) < len(point) or not (curve[:n] > 0).all():
            return point
        out[:n] = point[:n] * (curve[:n] / curve[0]) ** w
        return out
    if last == 0 or len(curve) < len(point):
        return point
    out[:n] = (1 - w) * point[:n] + w * hist[-1, 0] * curve[:n] / last
    return out


def cap_after_jump(point, hist, spec, ctx):
    """{k, rule}: no extrapolating a jump in the last step.
    rule median (default): the last one-step change is a jump when above k x the median of the earlier non-zero
    |changes|; then the forecast does not go further in the jump's direction than the last value.
    rule sigma (positive series): the last log change is a jump when above k x the std of the earlier log changes;
    then the forecast's log distance from the last value is capped at k x std x sqrt(step) (a k-sigma random-walk band)."""
    if hist is None or len(hist) < 3:
        return point
    k, x = float(spec.get("k", 3)), hist[:, 0]
    if spec.get("rule") == "sigma":
        if not (x > 0).all() or len(x) < 4:
            return point
        d = np.diff(np.log(x))
        sd = np.std(d[:-1])
        if not sd or abs(d[-1]) <= k * sd:
            return point
        band = k * sd * np.sqrt(np.arange(1, len(point) + 1))
        return x[-1] * np.exp(np.clip(np.log(np.maximum(point, 1e-12) / x[-1]), -band, band))
    d = np.diff(x)
    moves = np.abs(d[:-1])[np.abs(d[:-1]) > 0]  # usual size of a change; steps without a change do not shrink it
    if not len(moves) or abs(d[-1]) <= k * np.median(moves):
        return point
    return np.minimum(point, x[-1]) if d[-1] > 0 else np.maximum(point, x[-1])


STEPS = {"clip_nonneg": clip_nonneg, "shrink_to_last": shrink_to_last, "curve_shape": curve_shape,
         "cap_after_jump": cap_after_jump}
DEFAULT = [{"clip_nonneg": {}}]  # a recipe without `post`: as before the stages existed
