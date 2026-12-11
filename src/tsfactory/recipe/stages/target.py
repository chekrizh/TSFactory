"""Stage 2, target transform: what the model learns. Recipe key `target`, a list of steps run in order; forecasts are
mapped back by the inverses in reverse order. A step is `forward(ys, units, spec, ctx) -> (ys, state)` and
`inverse(preds, state, spec, ctx) -> preds` on lists of Darts TimeSeries (one per series unit)."""
import sys
import warnings

import numpy as np


def log1p_fwd(ys, units, spec, ctx):
    """log(1 + y) for non-negative targets; forecasts mapped back with expm1 (keeps the median)."""
    if any(float(y.values().min()) < 0 for y in ys):
        sys.exit("recipe: target step log1p needs non-negative targets")
    return [y.map(np.log1p) for y in ys], None


def log1p_inv(preds, state, spec, ctx):
    return [p.map(np.expm1) for p in preds]


def diff_fwd(ys, units, spec, ctx):
    """y_t - y_{t-d}; forecasts integrated back from the last d values."""
    d = int(spec)
    return [y.diff(periods=d) for y in ys], [y.values()[-d:] for y in ys]


def diff_inv(preds, tails, spec, ctx):
    d = int(spec)

    def integ(p, tail):
        v = p.all_values().copy()
        buf = np.concatenate([np.repeat(tail[:, :, None], v.shape[2], 2), v])
        for k in range(len(v)):
            buf[d + k] += buf[k]
        return p.with_values(buf[d:])
    return [integ(p, t) for p, t in zip(preds, tails)]


def mase_scale_fwd(ys, units, spec, ctx):
    """Divide each series by its seasonal-naive MAE: every series weighs equally in a global model, as in MASE."""
    s, scales = ctx["season"], []
    for y in ys:
        v = y.values()
        sc = np.nanmean(np.abs(v[s:] - v[:-s]), axis=0) if len(v) > s else np.ones(v.shape[1])
        scales.append(np.where(np.isfinite(sc) & (sc > 0), sc, 1.0))
    return [y.with_values(y.all_values() / c[None, :, None]) for y, c in zip(ys, scales)], scales


def mase_scale_inv(preds, scales, spec, ctx):
    return [p.with_values(p.all_values() * c[None, :, None]) for p, c in zip(preds, scales)]


def level_scale_fwd(ys, units, spec, ctx):
    """{window: N}: divide each series by the mean of its last N values (default: the horizon) before the cut, the end
    of the history the forecast starts from (no later value), and multiply the forecast back: a global model learns
    the shape, the level comes from the series. A series whose level is ~0, not positive or all missing over the
    window is left as it is."""
    n, scales = int((spec or {}).get("window") or ctx["horizon"]), []
    for y in ys:
        v = y.values()
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lv, typ = np.nanmean(v[-n:], axis=0), np.nanmean(np.abs(v), axis=0)
        scales.append(np.where(np.isfinite(lv) & (lv > 0) & (lv > 1e-3 * typ), lv, 1.0))
    return [y.with_values(y.all_values() / c[None, :, None]) for y, c in zip(ys, scales)], scales


def darts_fwd(ys, units, spec, ctx):
    """Any invertible Darts transformer, {class: Name, params: {...}} (built by the recipe resolver), fitted per series."""
    return spec.fit_transform(ys), spec


def darts_inv(preds, t, spec, ctx):
    return t.inverse_transform(preds)


def _ref(u, col):
    """The reference column of a unit, unscaled: from its future covariates (known) or its past ones."""
    for kind in ("future", "past"):
        s = u["raw"][kind]
        if s is not None and col in s.components:
            return s[col]
    raise SystemExit(f"recipe: target step relative_to: column {col!r} is not a covariate of the task")


def relative_to_fwd(ys, units, spec, ctx):
    """Model y / reference column (a price, a futures quote): {column, future: last | known, min_history, log}.
    log: true models log(y / reference) (the ratio's changes are relative; needs y > 0, else the series is left as
    it is). The forecast is multiplied back by the reference's value at the cut (future: last: the freshest value,
    also when the target itself ends earlier) or by its known future values (future: known, a known covariate).
    A series whose reference is not positive over its history, or has fewer than min_history points, is left as it is."""
    out, refs, lg = [], [], bool(spec.get("log"))
    for y, u in zip(ys, units):
        r = _ref(u, spec["column"])
        rv = r.slice_intersect(y).values()[:, 0] if r.start_time() <= y.start_time() else None
        if (rv is None or len(rv) != len(y) or len(rv) < int(spec.get("min_history", 1)) or not (rv > 0).all()
                or (lg and not (y.values() > 0).all())):
            out.append(y)
            refs.append(None)
            continue
        v = y.all_values() / rv[:, None, None]
        out.append(y.with_values(np.log(v) if lg else v))
        cut = y.end_time() + u.get("gap", 0) * y.freq  # the cut (inner checks: their own, gap 0): freshest reference
        refs.append((r, cut))
    return out, refs


def relative_to_inv(preds, refs, spec, ctx):
    out, lg = [], bool(spec.get("log"))
    for p, rc in zip(preds, refs):
        if rc is None:
            out.append(p)
            continue
        r, cut = rc
        if spec.get("future", "last") == "known":
            rv = r.slice(p.start_time(), p.end_time()).values()[:, 0]
            if len(rv) != len(p):
                raise SystemExit(f"recipe: relative_to future: known needs {spec['column']!r} on the whole horizon")
        else:
            rv = np.repeat(r.slice(r.start_time(), min(cut, r.end_time())).values()[-1, 0], len(p))
        v = p.all_values()
        out.append(p.with_values((np.exp(v) if lg else v) * rv[:, None, None]))
    return out


STEPS = {"log1p": (log1p_fwd, log1p_inv), "diff": (diff_fwd, diff_inv), "mase_scale": (mase_scale_fwd, mase_scale_inv),
         "level_scale": (level_scale_fwd, mase_scale_inv),
         "darts": (darts_fwd, darts_inv), "relative_to": (relative_to_fwd, relative_to_inv)}


def extra_length(steps):
    """Points a series loses to the steps (diff d loses d): added to the model's minimum history."""
    return sum(int(spec) for name, spec in steps if name == "diff")
