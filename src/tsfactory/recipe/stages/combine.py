"""Combine stage: how member forecasts become one (recipe `ensemble:`; kit/tricks/ensemble.md and the cards it names).

Fitted methods learn from the member store: every member's forecasts on the inner windows of the forecast window's
past (forecast.py holdout_score), scaled per series by its in-sample seasonal-naive error so series of any size weigh
alike. Anything fitted is scored walk-forward on the store (fitted on the windows before t, scored on t) and is used
only if it beats the median of the members there; with fewer than MIN_WINDOWS windows it falls back to equal weights.
Weights are global: estimated on all series pooled, applied to each.

Store S (build): A (N, h) actuals, F (M, N, h) member forecasts, B (4, N, h) simple baselines (last value, seasonal
naive, drift, mean), all scaled; W (N,) window index (0 = oldest); T (N, h) timestamps. N = (series, window) pairs.
"""
import itertools
import sys

import numpy as np

MIN_WINDOWS = 3  # windows to learn from before one is scored; fewer: equal weights (a lucky window must not pick)
FITTED = {"inverse_error", "best", "caruana", "stacking", "subset", "ewa", "hedge"}  # learn from the store
STORE_KEYS = ("select", "by_calendar", "bias_correction")


def needs_store(ens):
    """True when the recipe's ensemble learns anything from the inner windows."""
    segs = [ens] + list(ens.get("by_horizon") or []) + ([ens["by_calendar"]] if ens.get("by_calendar") else [])
    return len(ens.get("models") or []) > 1 and (any(sg.get("combine") in FITTED for sg in segs)
                                                 or any(ens.get(k) for k in STORE_KEYS))


def scale_of(hist, s):
    """In-sample mean |seasonal-naive error| of a history (h,) or (n,); else its mean |value|; else 1."""
    x = np.asarray(hist, float).ravel()
    x = x[np.isfinite(x)]
    for v in (np.mean(np.abs(x[s:] - x[:-s])) if len(x) > s else np.nan, np.mean(np.abs(x)) if len(x) else np.nan):
        if np.isfinite(v) and v > 0:
            return float(v)
    return 1.0


def baselines(hist, h, s):
    """Last value, seasonal naive, drift and mean forecasts of a history, (4, h)."""
    y = np.asarray(hist, float)
    y = y[np.isfinite(y)] if np.isfinite(y).any() else np.zeros(1)
    k = min(s, len(y))
    slope = (y[-1] - y[0]) / (len(y) - 1) if len(y) > 1 else 0.0
    return np.stack([np.repeat(y[-1], h), y[len(y) - k + np.arange(h) % k], y[-1] + slope * np.arange(1, h + 1),
                     np.repeat(y.mean(), h)])


def build(stores):
    """One store from each member's records [{key, w, a, f, b, ts, scale}], on the (series, window) pairs all have."""
    if not stores or any(not s for s in stores):
        return None
    keys = set.intersection(*[{(r["key"], r["w"]) for r in s} for s in stores])
    if not keys:
        return None
    by = [{(r["key"], r["w"]): r for r in s} for s in stores]
    order = sorted(keys, key=str)
    r0 = [by[0][k] for k in order]
    sc = np.array([r["scale"] for r in r0])[:, None]
    return {"A": np.stack([r["a"] for r in r0]) / sc, "F": np.stack([np.stack([b[k]["f"] for k in order]) / sc for b in by]),
            "B": np.stack([np.stack([r["b"][j] for r in r0]) / sc for j in range(4)]),
            "W": np.array([r["w"] for r in r0]), "T": np.stack([r["ts"] for r in r0])}


def sub(S, rows):
    return {k: (v[:, rows] if k in ("F", "B") else v[rows]) for k, v in S.items()}


def member_errors(S, mask, loss, discount=None):
    """Each member's mean loss over the masked cells; discount d weighs window w by d^(age)."""
    m = mask & np.isfinite(S["A"])
    ww = float(discount) ** (S["W"].max() - S["W"]) if discount else np.ones(len(S["W"]))
    cw = m * ww[:, None]
    L = loss(S["F"] - np.where(m, S["A"], 0)[None])
    return (np.where(m[None], L, 0) * cw[None]).sum((1, 2)) / max(cw.sum(), 1e-12)


def select(spec, c, idx, verbose=False):
    """spec select: [screen, islands] (in order) on member indexes idx, store c {S, mask, loss}; verbose: prints what
    it drops and why."""
    S, mask, loss = c["S"], c["mask"], c["loss"]
    say = (lambda m: print(m, file=sys.stderr)) if verbose else (lambda m: None)
    for how in spec.get("select") or []:
        name, opt = (how, {}) if isinstance(how, str) else next(iter(how.items()))
        e = member_errors(S, mask, loss)
        if name == "screen":  # worse than the best simple baseline (with a margin), at most max_members, duplicates flagged
            Sb = {**S, "F": S["B"]}
            base = member_errors(Sb, mask, loss).min()
            margin = float((opt or {}).get("margin", 0.0))  # 0 = must beat the best simple baseline (to revisit)
            keep = [k for k in idx if e[k] <= base * (1 + margin)] or [min(idx, key=lambda k: e[k])]
            if len(keep) < len(idx):
                say(f"ensemble screen: dropped members {sorted(set(idx) - set(keep))} (error vs best simple baseline "
                      f"{base:.4f}: {[round(float(e[k]), 4) for k in idx]})")
            keep = sorted(keep, key=lambda k: e[k])[:int((opt or {}).get("max_members", 5))]
            r = S["F"][keep][:, mask & np.isfinite(S["A"])] - S["A"][mask & np.isfinite(S["A"])][None]
            c = np.corrcoef(r) if len(keep) > 1 else np.ones((1, 1))
            dup = [(keep[a], keep[b]) for a, b in zip(*np.triu_indices(len(keep), 1))
                   if c[a, b] > float((opt or {}).get("duplicate_corr", 0.95))]
            if dup:  # a recommendation, not a drop: near-copies add little to an average
                say(f"ensemble screen: near-duplicate members (error correlation): {dup}")
            idx = sorted(keep)
        elif name == "islands":  # Kourentzes et al. 2019: cut the error-sorted members at the first outlying jump
            o = sorted(idx, key=lambda k: e[k])
            d = np.diff(e[o])
            if len(d) >= 2:
                q1, q3 = np.percentile(d, [25, 75])
                jump = np.nonzero(d > q3 + 1.5 * (q3 - q1))[0]
                if len(jump):
                    say(f"ensemble islands: kept {o[:jump[0] + 1]} of {o}")
                    o = o[:jump[0] + 1]
            idx = sorted(o)
        else:
            raise SystemExit(f"recipe: ensemble.select {name!r} unknown (screen, islands)")
    return idx


def _inverse_error(spec, F, A, e, c):
    """Bates-Granger without correlations, shrunk toward equal weights: lambda w + (1 - lambda) / N."""
    v = 1 / np.maximum(e, 1e-12)
    lam = float(spec.get("shrink", 1.0))
    return lam * v / v.sum() + (1 - lam) / len(v)


def _caruana(spec, F, A, e, c):
    """Greedy forward selection with replacement; weights = how often each member is picked."""
    cnt, cur = np.zeros(len(F)), np.zeros_like(A)
    for n in range(1, int(spec.get("size", 5)) + 1):
        j = int(np.argmin([c["loss"]((cur * (n - 1) + F[k]) / n - A).mean() for k in range(len(F))]))
        cnt[j] += 1
        cur = (cur * (n - 1) + F[j]) / n
    return cnt


def _stacking(spec, F, A, e, c):
    """Non-negative weights summing to 1, least squares."""
    from scipy.optimize import minimize
    r = minimize(lambda x: np.mean((x @ F - A) ** 2), np.full(len(F), 1 / len(F)), method="SLSQP",
                 bounds=[(0, 1)] * len(F), constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}])
    return np.clip(r.x, 0, None)


def _subset(spec, F, A, e, c):
    """Complete subset regressions (Elliott et al. 2013): least squares on every k-subset of members, averaged."""
    k, w = min(int(spec.get("k", 2)), len(F)), np.zeros(len(F))
    subsets = list(itertools.combinations(range(len(F)), k))
    for sb in subsets:
        w[list(sb)] += np.linalg.lstsq(F[list(sb)].T, A, rcond=None)[0]
    return w / len(subsets)


def _ewa(spec, F, A, e, c):
    """Exponentially weighted average over the windows in time order; share > 0: fixed share."""
    S, idx = c["S"], c["idx"]
    eta, share = float(spec.get("eta", 2.0)), float(spec.get("share", 0.0))
    v = np.full(len(F), 1 / len(F))
    for t in np.unique(S["W"]):
        lt = member_errors(sub(S, S["W"] == t), c["mask"][S["W"] == t], c["loss"])[idx]
        v = v * np.exp(-eta * lt / max(lt.mean(), 1e-12))
        v = (1 - share) * v / v.sum() + share / len(F)
    return v


FIT = {"inverse_error": _inverse_error, "best": lambda spec, F, A, e, c: (np.arange(len(e)) == np.argmin(e)) * 1.0,
       "caruana": _caruana, "stacking": _stacking, "subset": _subset, "ewa": _ewa}


def weights(spec, c, idx):
    """The fitted combiner of spec over members idx; c: {S, mask, loss, M}. A weight vector (M,), or a string (median,
    trimmed) for combiners that are not weighted sums."""
    name, S, w = spec.get("combine", "mean"), c["S"], np.zeros(c["M"])
    if name in ("median", "trimmed"):
        return name
    if name != "mean" and name not in FIT:
        raise SystemExit(f"recipe: ensemble.combine {name!r} unknown (mean, median, trimmed, inverse_error, best, "
                         f"caruana, stacking, subset, ewa, hedge)")
    if name == "mean" or len(np.unique(S["W"])) < MIN_WINDOWS:
        w[idx] = np.asarray(spec["weights"], float)[idx] if spec.get("weights") else 1.0
        return w / w.sum()
    m = c["mask"] & np.isfinite(S["A"])
    e = member_errors(S, c["mask"], c["loss"], spec.get("discount"))[idx]
    w[idx] = FIT[name](spec, S["F"][idx][:, m], S["A"][m], e, {**c, "idx": idx})
    return w if name == "subset" else w / w.sum()  # subset: regression weights, not renormalised


def apply(fit, P):
    """Combine P (M, ...) with a fitted combiner (kind, payload, member indexes)."""
    kind, pay, idx = fit
    if kind == "w":
        return np.tensordot(pay, P, 1)
    if kind == "hedge":
        v, fits = pay
        return sum(x * apply(f, P) for x, f in zip(v, fits))
    X = np.sort(P[idx], 0)
    if kind == "median":
        return np.median(X, 0)
    k = min(int(np.floor(float(pay.get("trim", 0.2)) * len(idx))), (len(idx) - 1) // 2)  # trimmed: k each end
    if pay.get("winsorize") and k:
        lo, hi = X[k].copy(), X[len(X) - k - 1].copy()
        X[:k], X[len(X) - k:] = lo, hi
        return X.mean(0)
    return X[k:len(X) - k].mean(0)


def fit_raw(spec, c, idx):
    """spec fitted on store c["S"] (cells c["mask"]) without checks."""
    w = weights(spec, c, idx)
    return (w, spec, idx) if isinstance(w, str) else ("w", w, idx)


def candidates(spec):
    """hedge candidates: the listed combiners, the mean always among them."""
    c = list(spec.get("candidates") or ["mean", "stacking"])
    return [{**spec, "combine": k} for k in (c if "mean" in c else ["mean", *c])]


class Combiner:
    """A fitted ensemble: point(P (M, h), ts (h,), scale) -> (h,); members(): indexes used (quantile combination).

    Walk-forward: window t is scored by a combiner fitted on the windows that ended before t began (`gap` windows
    back: inner windows `step` apart overlap when step < h), and only when at least MIN_WINDOWS such windows exist."""

    def __init__(self, ens, S, M, loss, h):
        self.ens, self.h, self.M, self.S, self.loss = ens, h, M, S, loss
        self.gap = -(-h // int(ens.get("step") or h))  # windows that overlap a window's past are not learned from
        self.full = np.ones((len(S["W"]), h), bool) if S else None
        ws = np.unique(S["W"]) if S else np.array([])
        self.scored = [t for t in ws if (ws <= t - self.gap).sum() >= MIN_WINDOWS]
        self.ok = S is not None and len(ws) >= MIN_WINDOWS
        if needs_store(ens) and not self.scored:
            print(f"ensemble: too few inner windows ({len(ws)}) to learn and check: equal weights, no select, no bias "
                  f"correction", file=sys.stderr)
        self.ok = self.ok and bool(self.scored)
        self.check = ens.get("beat_median", True)
        allm = list(range(M))
        self.idx = select(ens, self._c(S, self.full), allm, verbose=True) if self.ok and ens.get("select") else allm
        self.top = self._fit(ens, self.full, self.idx, top=True)
        self.parts = []  # (kind, steps mask or calendar bag, spec, fit)
        for sg in ens.get("by_horizon") or []:
            a, b = sg["steps"]
            ix = list(sg.get("members") or self.idx)
            if not (1 <= a <= b <= h) or not all(0 <= k < M for k in ix):
                raise SystemExit(f"recipe: ensemble.by_horizon steps {sg['steps']} must be 1 <= first <= last <= {h}, "
                                 f"members indexes into models (0..{M - 1})")
            cm = np.zeros(h, bool)
            cm[a - 1:b] = True
            self.parts.append(("steps", cm, sg, self._fit(sg, self.full & cm[None] if S else None, ix, fixed="members" in sg)))
        cal = ens.get("by_calendar")
        for bag in (cal or {}).get("bags") or []:  # calendar bags are applied after by_horizon: they win where both
            m = np.isin(calendar(S["T"], cal["by"]), bag) if S else None
            self.parts.append(("calendar", bag, cal, self._fit(cal, m, self.idx)))
        self.bias = self._bias() if self.ok and ens.get("bias_correction") else []

    def _c(self, S, mask):
        return {"S": S, "mask": mask, "loss": self.loss, "M": self.M}

    def _fit(self, spec, mask, idx, top=False, fixed=False):
        """spec fitted on the whole store; a learned one (or a fixed member subset) must beat the median walk-forward."""
        name = spec.get("combine", "mean")
        learned = name in FITTED or (top and spec.get("select")) or fixed
        if not self.ok or not learned:
            return fit_raw({**spec, "combine": "mean"} if name in FITTED else spec, self._c(self.S, mask), idx)
        if name == "hedge":  # Hedge over candidate combiners, by their walk-forward losses
            cands = candidates(spec)
            lw = np.nan_to_num(np.array([self.window_losses(self.walk(k, mask, idx), mask) for k in cands]))
            v = np.exp(-float(spec.get("eta", 2.0)) * lw.sum(1) / max(lw.mean(), 1e-12))
            fit = ("hedge", (v / v.sum(), [fit_raw(k, self._c(self.S, mask), idx) for k in cands]), idx)
        else:
            fit = fit_raw(spec, self._c(self.S, mask), idx)
        if spec.get("beat_median", self.check):  # the rule: anything learned must beat the median, walk-forward
            pool = list(range(self.M)) if top and spec.get("select") else idx  # select again inside each step
            mine = np.nanmean(self.window_losses(self.walk(spec, mask, pool, top), mask))
            med = np.nanmean(self.window_losses(self.walk({"combine": "median"}, mask, list(range(self.M))), mask))
            print(f"ensemble {name}: walk-forward loss {mine:.4f} vs median {med:.4f}", file=sys.stderr)
            if not mine < med:
                print(f"ensemble {name}: does not beat the median of the members: median used", file=sys.stderr)
                return "median", {"_spec": {"combine": "median"}}, list(range(self.M))
        return fit

    def walk(self, spec, mask, idx, top=False):
        """Walk-forward combos (N, h) of spec on the scored windows (nan elsewhere)."""
        S = self.S
        C = np.full_like(S["A"], np.nan)
        if spec.get("combine") == "hedge":  # online: candidate weights from the losses of windows that ended before t
            cands = [self.walk(k, mask, idx) for k in candidates(spec)]
            lw = np.nan_to_num(np.array([self.window_losses(x, mask) for x in cands]))
            for j, t in enumerate(self.scored):
                past = np.array([u <= t - self.gap for u in self.scored])
                v = np.exp(-float(spec.get("eta", 2.0)) * lw[:, past].sum(1) / max(lw.mean(), 1e-12))
                C[S["W"] == t] = sum(x * k[S["W"] == t] for x, k in zip(v / v.sum(), cands))
            return C
        for t in self.scored:
            tr, te = S["W"] <= t - self.gap, S["W"] == t
            St = sub(S, tr)
            ix = select(spec, self._c(St, mask[tr]), idx) if top and spec.get("select") else idx
            C[te] = apply(fit_raw(spec, self._c(St, mask[tr]), ix), S["F"][:, te])
        return C

    def window_losses(self, C, mask):
        """Mean loss of combos C on the masked cells of each scored window."""
        out = []
        for t in self.scored:
            te = self.S["W"] == t
            m = mask[te] & np.isfinite(self.S["A"][te]) & np.isfinite(C[te])
            out.append(float(self.loss(C[te] - self.S["A"][te])[m].mean()) if m.any() else np.nan)
        return np.array(out)

    def walk_point(self):
        """Walk-forward combos of the whole fitted combination, as point() builds it (top, then the parts)."""
        def eff(spec, fit, idx):
            return ({"combine": "median"}, list(range(self.M))) if fit[0] == "median" and spec.get("combine") != \
                "median" else (spec, idx)
        sp, ix = eff(self.ens, self.top, list(range(self.M)) if self.ens.get("select") else self.idx)
        C = self.walk(sp, self.full, ix, sp is self.ens)
        for kind, sel, sg, fit in self.parts:
            sp, ix = eff(sg, fit, fit[2])
            Cp = self.walk(sp, self.full, ix)
            m = np.broadcast_to(sel, C.shape) if kind == "steps" else np.isin(calendar(self.S["T"], sg["by"]), sel)
            C[m] = Cp[m]
        return C

    def _bias(self):
        """bias_correction: true | {segments: [[1, 3], [4, 12]], slope: false}: per segment the mean error of the
        walk-forward combinations is removed (slope: true fits y = a + b combo); kept only if it lowers the loss on
        later windows (each fitted on the windows before)."""
        bc = self.ens["bias_correction"]
        bc = bc if isinstance(bc, dict) else {}
        segs, slope = bc.get("segments") or [[1, self.h]], bool(bc.get("slope"))
        S, out = self.S, []
        C = self.walk_point()
        sc = self.scored
        for a, b in segs:
            sl = slice(a - 1, b)
            before, after = [], []
            for j, t in enumerate(sc):
                tr = np.isin(S["W"], [u for u in sc if u <= t - self.gap])
                if not tr.any():
                    continue
                te = S["W"] == t
                k0, k1 = line(C[tr, sl], S["A"][tr, sl], slope)
                before.append(np.nanmean(self.loss(C[te, sl] - S["A"][te, sl])))
                after.append(np.nanmean(self.loss(k0 + k1 * C[te, sl] - S["A"][te, sl])))
            allr = np.isin(S["W"], sc)
            if after and np.mean(after) < np.mean(before):
                out.append((a, b, *line(C[allr, sl], S["A"][allr, sl], slope)))
                print(f"ensemble bias_correction steps {a}-{b}: a {out[-1][2]:.3f} b {out[-1][3]:.3f} (walk-forward "
                      f"loss {np.mean(after):.4f} vs {np.mean(before):.4f})", file=sys.stderr)
            else:
                print(f"ensemble bias_correction steps {a}-{b}: no gain walk-forward, not applied", file=sys.stderr)
        return out

    def point(self, P, ts, scale):
        out = apply(self.top, P)
        for kind, sel, sg, fit in self.parts:
            m = sel if kind == "steps" else np.isin(calendar(ts, sg["by"]), sel)
            out[m] = apply(fit, P)[m]
        for a, b, k0, k1 in self.bias:  # a is in scaled units
            out[a - 1:b] = k0 * scale + k1 * out[a - 1:b]
        return out

    def members(self):
        """Members with a part in the point combination (top and segments)."""
        used = set()
        for kind, pay, idx in [self.top] + [p[3] for p in self.parts]:
            if kind == "hedge":
                used |= set(idx)
            else:
                used |= {k for k in idx if kind != "w" or pay[k] != 0}
        return sorted(used)


def calendar(ts, by):
    """The calendar field `by` (dayofweek, month, hour, ...) of timestamps, same shape."""
    import pandas as pd
    t = np.asarray(ts, "datetime64[ns]")
    return getattr(pd.DatetimeIndex(t.ravel()), by).to_numpy().reshape(t.shape)


def line(x, y, slope=True):
    """Least-squares a, b of y = a + b x on the finite pairs (slope false: b = 1, a = mean of y - x); (0, 1) with too
    few."""
    x, y = np.ravel(x), np.ravel(y)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() <= 2:
        return 0.0, 1.0
    return tuple(np.polyfit(x[ok], y[ok], 1)[::-1]) if slope else (float(np.mean(y[ok] - x[ok])), 1.0)


def width(x):
    """10-90% width of samples (h, samples) per step."""
    return np.quantile(x, 0.9, axis=1) - np.quantile(x, 0.1, axis=1)


def quantiles(spec, smp, point, qs, idx):
    """Quantile columns {q: (h,)} from member samples smp [(h, samples)] (members idx used), all centred on the final
    point forecast (after post steps):
    pool (default): all samples pooled, shifted to the point forecast; median / mean (Vincentization): each level's
    member quantiles combined, then sorted across levels; trimmed {trim: k, side: exterior | interior}: per level drop
    the k most extreme (exterior: narrower) or k most central (interior: wider) member quantiles; pool_adjusted: the
    pooled samples' shape, its spread scaled to the members' mean 10-90% width."""
    how = spec.get("quantiles", "pool")
    how, opt = (how, {}) if isinstance(how, str) else next(iter(how.items()))
    smp = [smp[k] for k in idx]
    if how in ("pool", "pool_adjusted"):
        S = np.concatenate(smp, axis=1)
        D = S - np.median(S, axis=1, keepdims=True)
        f = 1.0
        if how == "pool_adjusted":
            f = np.mean([width(x) for x in smp], 0) / np.maximum(width(D), 1e-12)
        return {q: point + np.quantile(D, q, axis=1) * f for q in qs}
    Q = np.stack([np.quantile(x, qs, axis=1) for x in smp])  # (M, levels, h)
    med = np.stack([np.median(x, axis=1) for x in smp])[:, None]  # (M, 1, h)
    if how in ("median", "mean"):
        R, c = getattr(np, how)(Q, 0), getattr(np, how)(med, 0)
    elif how == "trimmed":
        k, side = min(int((opt or {}).get("trim", 1)), (len(smp) - 1) // 2), (opt or {}).get("side", "exterior")
        X, Xm = np.sort(Q, 0), np.sort(med, 0)
        R = np.empty(Q.shape[1:])
        for j, q in enumerate(qs):
            lo = (q < 0.5) == (side == "exterior") or q == 0.5
            hi = (q > 0.5) == (side == "exterior") or q == 0.5
            R[j] = X[k if lo else 0:len(X) - (k if hi else 0), j].mean(0)
        c = Xm[k:len(Xm) - k].mean(0)
    else:
        raise SystemExit(f"recipe: ensemble.quantiles {how!r} unknown (pool, median, mean, trimmed, pool_adjusted)")
    R = np.sort(R, 0) + (point - c[0])  # centred on the final point forecast, as pool is
    return {q: R[j] for j, q in enumerate(qs)}
