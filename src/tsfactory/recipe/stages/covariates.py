"""Stage 3, covariates: which columns the model sees. Recipe key `covariates.steps`, a list run in order.

Two kinds of step, by what they need:
- ON_DATA: `step(p, f, cols, spec, ctx) -> (p, f, cols)` on one series' past and future rows (DataFrames) before they
  become TimeSeries; cols = {"past": [...], "future": [...]} are the columns that become past / future covariates.
- ON_TARGET: `step(units, ys, spec, ctx)` after the target transform (it reads the transformed target ys) and after
  covariate scaling; it changes units' "past" / "future" TimeSeries in place."""
import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset


def as_list(spec):
    return spec if isinstance(spec, list) else [spec]


def fourier_terms(ts, freq, spec):
    """sin/cos pairs per {period: P (in steps, may be fractional), k: pairs}, from the step number since 1970."""
    off = to_offset(freq)
    rule = off.rule_code.replace("MS", "M").replace("QS", "Q").replace("YS", "Y")
    t = pd.DatetimeIndex(ts).to_period(rule).asi8 / max(off.n, 1)
    cols = {}
    for f in spec:
        for j in range(1, int(f.get("k", 1)) + 1):
            a = 2 * np.pi * j * t / float(f["period"])
            cols[f"sin{f['period']}_{j}"], cols[f"cos{f['period']}_{j}"] = np.sin(a), np.cos(a)
    return pd.DataFrame(cols)


def fourier(p, f, cols, spec, ctx):
    """sin/cos calendar terms as future covariates: {period: P, k: pairs} or a list of them."""
    tsc, freq, spec = ctx["meta"]["timestamp_column"], ctx["meta"]["freq"], as_list(spec)
    tp, tf = fourier_terms(p[tsc], freq, spec), fourier_terms(f[tsc], freq, spec)
    p, f = pd.concat([p.reset_index(drop=True), tp], axis=1), pd.concat([f.reset_index(drop=True), tf], axis=1)
    return p, f, {**cols, "future": cols["future"] + list(tp.columns)}


def rolling(units, ys, spec, ctx):
    """Window statistics of the (transformed) target as extra past covariates: {function: mean, window: 7} or a list."""
    tr = [{"mode": "rolling", **x} for x in as_list(spec)]
    for u, y in zip(units, ys):
        r = y.window_transform(transforms=tr, keep_non_transformed=False)
        r = r.with_values(np.nan_to_num(r.all_values(copy=False))).with_static_covariates(None)
        u["past"] = r if u["past"] is None else u["past"].slice_intersect(r).stack(r.slice_intersect(u["past"]))


def hold_last(p, f, cols, spec, ctx):
    """{columns: [..]}: a past column becomes known in the future, held flat at its last observed value (a price,
    rate, quote or stock level as of the forecast date). The data cut before each validation window ends at the
    window's cut, so validation holds the value it had there; inner checks hold it too (it is marked as_of)."""
    meta = ctx["meta"]
    for c in spec["columns"]:
        if c not in meta["past_dynamic_columns"]:
            raise SystemExit(f"recipe: covariates step hold_last: {c} is not a past column of the task")
        last = p[c].dropna()
        f = f.assign(**{c: last.iloc[-1] if len(last) else np.nan})
        meta.setdefault("known_dynamic_kind", {})[c] = "as_of"
        if c not in cols["future"]:
            cols = {**cols, "future": cols["future"] + [c]}
    return p, f, cols


def columns(p, f, cols, spec, ctx):
    """{past: [..], future: [..]}: only these covariates (a missing list keeps that kind as it is). A known column may
    be used as past; a past column never as future (its future is not known)."""
    known = ctx["meta"]["known_dynamic_columns"]
    if bad := [c for c in spec.get("future", []) if c not in known]:
        raise SystemExit(f"recipe: covariates step columns: {bad} are not known columns, they cannot be future")
    if bad := [c for c in spec.get("past", []) if c not in known + ctx["meta"]["past_dynamic_columns"]]:
        raise SystemExit(f"recipe: covariates step columns: {bad} are not covariates of the task")
    return p, f, {k: list(spec.get(k, cols[k])) for k in ("past", "future")}


def covariate_changes(p, f, cols, spec, ctx):
    """{columns: [..], steps: [1, ..], log: false, deviation_from_mean: false | true | N}: new covariates from a column.
    c_chg<s> = its change over s steps (log: the log change log(c_t / c_(t-s)), for positive columns: relative moves).
    c_dev = its deviation from its own mean so far (true) or over the last N steps (N), log too with log: true; only
    values up to each step, never later ones. Each new column goes where c goes (past or future)."""
    tsc = ctx["meta"]["timestamp_column"]
    cols = {k: list(v) for k, v in cols.items()}
    for c in spec["columns"]:
        kind = "future" if c in cols["future"] else "past"
        both = pd.concat([p[[tsc, c]], f[[tsc, c]]] if kind == "future" else [p[[tsc, c]]], ignore_index=True)[c]
        lg = bool(spec.get("log")) and (both.dropna() > 0).all()
        x = np.log(both) if lg else both
        new = {f"{c}_chg{s}": x - x.shift(int(s)) for s in spec.get("steps", [1])}
        dev = spec.get("deviation_from_mean")
        if dev:
            mean = x.expanding().mean() if dev is True else x.rolling(int(dev), min_periods=1).mean()
            new[f"{c}_dev"] = x - mean
        for n, v in new.items():
            p = p.assign(**{n: v.to_numpy()[:len(p)]})
            if kind == "future":
                f = f.assign(**{n: v.to_numpy()[len(p):]})
            cols[kind].append(n)
    return p, f, cols


ON_DATA = {"fourier": fourier, "hold_last": hold_last, "columns": columns,
           "covariate_changes": covariate_changes}
ON_TARGET = {"rolling": rolling}
