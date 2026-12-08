"""Train from the recipe ($RECIPE, default train_config.yaml) and forecast one window: python kit/forecast.py WINDOW_DIR
(from the task folder)

Fixed pipeline (the recipe is the only thing that changes). WINDOW_DIR holds past.csv, future.csv, task.json and maybe
static.csv; this writes WINDOW_DIR/forecast.csv: id, timestamp, then per target T the point forecast `T` (median) and,
for probabilistic recipes, the quantiles `T|q`. Every model is fitted on this window's past only.
Everything in train_config.yaml is resolved generically against Darts, so any Darts model, transformer, likelihood,
torch loss or Lightning callback can be named by class. See train_config.yaml for the recipe format.
"""
import itertools
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pandas.tseries.frequencies import to_offset

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import logging

logging.disable(logging.WARNING)

import darts.models as dm
from metrics import series_error
from darts import TimeSeries
from darts.dataprocessing import transformers as dt
from darts.dataprocessing.transformers import (
    MissingValuesFiller,
    Scaler,
    StaticCovariatesTransformer,
)
from darts.models.forecasting.forecasting_model import LocalForecastingModel
from darts.models.forecasting.torch_forecasting_model import TorchForecastingModel

HERE = Path(__file__).resolve().parent


def namespaces():
    import torch.nn
    from darts.utils import likelihood_models
    from pytorch_lightning import callbacks
    spaces = [dm, dt, likelihood_models, torch.nn, callbacks]
    try:
        from darts.utils.likelihood_models import (
            sklearn as lsk,  # regression-model likelihoods, if present
        )
        spaces.append(lsk)
    except ImportError:
        pass
    return spaces


def resolve(v, ctx):
    """{class: Name, params: {...}} -> instance; '$season' / '$horizon' -> numbers; recurse into lists and dicts."""
    if isinstance(v, str) and v.startswith("$"):
        return ctx[v[1:]]
    if isinstance(v, list):
        return [resolve(x, ctx) for x in v]
    if isinstance(v, dict):
        if "class" in v and set(v) <= {"class", "params"}:
            return find_class(v["class"])(**resolve(v.get("params") or {}, ctx))
        return {k: resolve(x, ctx) for k, x in v.items()}
    return v


def find_class(name):
    for ns in namespaces():
        if hasattr(ns, name):
            return getattr(ns, name)
    sys.exit(f"train_config.yaml: unknown class {name!r} (not in darts.models, darts transformers, likelihoods, "
             f"torch.nn or pytorch_lightning.callbacks)")


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    import torch
    torch.manual_seed(s)


def numbers_only(past, fut, cols):
    """Covariates must be numbers: the data-prep stage encodes text (check_passport.py rejects it there)."""
    text = [c for c in cols for df in (past, fut) if c in df and not pd.api.types.is_numeric_dtype(df[c])]
    if text:
        sys.exit(f"covariates hold text, not numbers: {', '.join(sorted(set(text)))}; encode them in data prep")


def load(wdir, meta, cfg):
    idc, tsc, freq = meta["id_column"], meta["timestamp_column"], meta["freq"]
    targets, known, pastc = meta["target_columns"], meta["known_dynamic_columns"], meta["past_dynamic_columns"]
    past = pd.read_csv(wdir / "past.csv", parse_dates=[tsc])
    fut = pd.read_csv(wdir / "future.csv", parse_dates=[tsc])
    past[idc], fut[idc] = past[idc].astype(str), fut[idc].astype(str)
    numbers_only(past, fut, known + pastc)
    empty = [c for c in known + pastc if past[c].isna().all()]  # a covariate with no value at all carries nothing
    if empty:
        print(f"covariates with no values, not used: {', '.join(empty)}", file=sys.stderr)
        known, pastc = [c for c in known if c not in empty], [c for c in pastc if c not in empty]
    med = past[known + pastc].median(numeric_only=True).fillna(0.0).to_dict()  # for a column empty in one series
    fut = fut.sort_values([idc, tsc], kind="stable")
    ids = list(dict.fromkeys(fut[idc]))
    past = past[past[idc].isin(ids)].sort_values([idc, tsc])
    n_keep = cfg.get("series", {}).get("train_length")
    if n_keep:
        past = past.groupby(idc, sort=False).tail(int(n_keep))
    static = None
    if cfg.get("covariates", {}).get("static") and (wdir / "static.csv").exists():
        static = pd.read_csv(wdir / "static.csv")
        static[idc] = static[idc].astype(str)
        static = static.set_index(idc)

    how_fill = cfg.get("series", {}).get("fill") or "auto"
    fill = MissingValuesFiller(fill=0.0 if how_fill == "zero" else "auto")
    season = max(1, meta["seasonality"])
    fourier = cfg.get("covariates", {}).get("fourier") or []

    def to_ts(df, cols, sid):
        s = TimeSeries.from_dataframe(df, time_col=tsc, value_cols=cols, fill_missing_dates=True, freq=freq)
        s = s.astype(np.float32)
        if how_fill == "seasonal":  # a gap takes the value one season earlier; what is left is interpolated
            v = s.all_values()
            for t in range(season, len(v)):
                v[t] = np.where(np.isnan(v[t]), v[t - season], v[t])
            s = s.with_values(v)
        s = fill.transform(s) if s.n_timesteps > 1 else s
        v = s.all_values()  # a column with no value in this series: the column's median over all series
        for j, c in enumerate(cols):
            v[:, j][np.isnan(v[:, j])] = med.get(c, 0.0)
        s = s.with_values(v)
        if static is not None and sid in static.index:
            s = s.with_static_covariates(static.loc[[sid]].reset_index(drop=True))
        return s

    pg, fg = dict(tuple(past.groupby(idc, sort=False))), dict(tuple(fut.groupby(idc, sort=False)))
    data = {}
    for i in ids:
        p, f = pg.get(i), fg[i]
        y = to_ts(p, targets, i) if p is not None and p[targets].notna().any().any() else None
        pc = to_ts(p, pastc, i) if pastc and y is not None else None
        fc = None
        if (known or fourier) and y is not None:
            both = pd.concat([p[[tsc] + known], f[[tsc] + known]]).drop_duplicates(tsc, keep="last")
            both = pd.concat([both.reset_index(drop=True), fourier_terms(both[tsc], freq, fourier)], axis=1)
            fc = to_ts(both, [c for c in both.columns if c != tsc], i)
        data[i] = {"y": y, "past": pc, "future": fc, "fut_ts": f[tsc].to_numpy()}
    return data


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


def split_targets(data, targets, joint):
    """Series units: one per id (all targets as components) when joint, else one per (id, target)."""
    units = []
    for i, d in data.items():
        if d["y"] is None or joint:
            units.append(dict(key=(i, None), **d))
        else:
            for t in targets:
                units.append(dict(key=(i, t), **{**d, "y": d["y"][t]}))
    return units


def device(cfg):
    """fit.accelerator: auto (default) picks cuda, else mps, else cpu; or name one."""
    choice = (cfg.get("fit") or {}).get("accelerator") or "auto"
    if choice != "auto":
        return choice
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


PERMISSIVE = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"}


def licence_check(name):
    """Stop on a model whose pretrained weights are not under a permissive licence, unless the task allows them.

    Licences are the `license` fields of zero_models.yaml; the task's choice is licenses.yaml (tsf train
    --allow-noncommercial). A forecast made with such weights may not be usable commercially, so it is opt-in."""
    zm = HERE / "zero_models.yaml"
    if not zm.exists():
        return
    lic = {e["model"]["class"]: e["license"] for fam in yaml.safe_load(zm.read_text()).values()
           for e in fam.values() if e.get("license")}
    if name not in lic or lic[name] in PERMISSIVE:
        return
    allowed = Path("licenses.yaml")  # the task's choice, in the task folder (cwd)
    if allowed.exists() and (yaml.safe_load(allowed.read_text()) or {}).get("allow_noncommercial"):
        return
    sys.exit(f"{name}: its weights are under {lic[name]}, not a permissive licence, and this task does not allow such "
             "models (`tsf train --allow-noncommercial` allows them)")


def make_model(spec, ctx, params=None):
    p = resolve(dict(spec.get("params") or {}), ctx)
    if params:
        p.update(params)
    licence_check(spec["class"])
    cls = find_class(spec["class"])
    if isinstance(p.get("input_chunk_length"), list):  # foundation models take a (min, max) context range
        p["input_chunk_length"] = tuple(p["input_chunk_length"])
    if issubclass(cls, TorchForecastingModel):
        p["pl_trainer_kwargs"] = {"accelerator": device(ctx["cfg"]), "enable_progress_bar": False,
                                  "enable_model_summary": False, "logger": False, **p.get("pl_trainer_kwargs", {})}
    return cls(**p)


def covs(model, units, use):
    kw = {}
    if use.get("past", True) and model.supports_past_covariates and all(u["past"] is not None for u in units):
        kw["past_covariates"] = [u["past"] for u in units]
    if use.get("future", True) and model.supports_future_covariates and all(u["future"] is not None for u in units):
        kw["future_covariates"] = [u["future"] for u in units]
    return kw


def fit_predict(spec, units, ys, ctx, params=None):
    """Fit spec on the (transformed) target series ys and predict h steps; returns one TimeSeries per unit."""
    h, cfg = ctx["horizon"], ctx["cfg"]
    use = cfg.get("covariates", {})
    ns = cfg.get("predict", {}).get("num_samples")  # default: local models their own point forecast, others 200
    model = make_model(spec, ctx, params)
    ns = int(ns) if ns else (1 if isinstance(model, LocalForecastingModel) else 200)
    if ns == 1 and isinstance(model, TorchForecastingModel) and getattr(model, "likelihood", None) is not None:
        ns = 200  # one sample of a torch likelihood is a random draw, not the median
    if isinstance(model, LocalForecastingModel):  # one model per series, fitted in parallel processes
        from joblib import Parallel, delayed

        def one(u, y):
            m = make_model(spec, ctx, params)
            kw = {k: v[0] for k, v in covs(m, [u], use).items()}
            y = y.astype(np.float64)  # some local models (FourTheta) fail on float32
            m.fit(y, **kw)
            return m.predict(h, num_samples=ns if m.supports_probabilistic_prediction else 1, **kw)
        n_jobs = int(cfg.get("fit", {}).get("n_jobs") or os.cpu_count() or 1)
        return Parallel(n_jobs=n_jobs if len(ys) > 1 else 1)(delayed(one)(u, y) for u, y in zip(units, ys))
    kw = covs(model, units, use)
    fit_kw = {**kw}
    val = int(cfg.get("fit", {}).get("val_length", 0) or 0)
    if val and isinstance(model, TorchForecastingModel) and all(len(y) > val + 2 * model.min_train_series_length
                                                                 for y in ys):
        fit_kw.update(series=[y[:-val] for y in ys], val_series=[y[-val - model.min_train_series_length:] for y in ys])
        for k in list(kw):
            fit_kw["val_" + k] = kw[k]
    else:
        fit_kw["series"] = ys
    if cfg.get("fit", {}).get("sample_weight") and model.supports_sample_weight:
        fit_kw["sample_weight"] = cfg["fit"]["sample_weight"]
    model.fit(**fit_kw)
    return model.predict(h, series=ys, num_samples=ns if model.supports_probabilistic_prediction else 1, **kw)


def holdout_score(spec, data, meta, ctx, params, n_windows):
    """Mean task metric of spec (with params) over the last n_windows horizons of each series (rolling origins).

    The whole member pipeline (log1p, diff, scaling, transforms, fit, back-transform) runs on the history cut before
    each window, and the forecast is scored on the original scale, as validate.py scores the final forecast."""
    h, s = ctx["horizon"], ctx["season"]
    scores = []
    for w in range(n_windows, 0, -1):
        cut = w * h
        dw = {i: {**d, "y": d["y"][:-cut] if d["y"] is not None and len(d["y"]) > cut + s else None}
              for i, d in data.items()}
        out, _, how = run_member(spec, dw, meta, {**ctx, "inner": True}, params)
        for (i, t), v in out.items():
            if how[(i, t)] != "model":
                continue
            y = data[i]["y"] if t is None else data[i]["y"][t]
            n0 = len(dw[i]["y"])
            yv = y.values()
            scores.append(series_error(ctx["metric"], yv[n0:n0 + h], np.median(v, 2), yv[:n0], s))
    return float(np.nanmean(scores)) if scores else np.inf


def search(spec, data, meta, ctx):
    """Pick params from spec['search'] (a grid) by holdout_score over `search_windows` rolling origins."""
    grid = spec.get("search") or {}
    if not grid:
        return None
    keys, nw = list(grid), int(spec.get("search_windows", 3))
    best, best_score = None, np.inf
    for combo in itertools.product(*[grid[k] for k in keys]):
        params = resolve(dict(zip(keys, combo)), ctx)
        try:
            sc = holdout_score(spec, data, meta, ctx, params, nw)
        except (ValueError, RuntimeError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError) as e:  # an invalid combination is skipped, not fatal
            print(f"search: {dict(zip(keys, combo))} failed: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        print(f"search: {dict(zip(keys, combo))} -> {ctx['metric']} {sc:.4f} over {nw} window(s)", file=sys.stderr)
        if sc < best_score:
            best, best_score = params, sc
    return best


def run_member(spec, data, meta, ctx, params=None):
    cfg = ctx["cfg"]
    targets = meta["target_columns"]
    probe = make_model(spec, ctx)
    joint = cfg.get("series", {}).get("joint_targets", False) and probe.supports_multivariate
    units = split_targets(data, targets, joint or len(targets) == 1)
    min_len = max(int(getattr(probe, "min_train_series_length", 1) or 1), 2) + int(resolve(cfg.get("series", {}).get("diff"), ctx) or 0)
    good = [u for u in units if u["y"] is not None and len(u["y"]) >= min_len]
    short = [u for u in units if u not in good]  # before good is copied below
    good = [dict(u) for u in good]
    if cfg.get("covariates", {}).get("scale", True):  # covariates min-max scaled per series (torch models need it)
        for kind in ("past", "future"):
            if good and all(u[kind] is not None for u in good):
                for u, c in zip(good, Scaler().fit_transform([u[kind] for u in good])):
                    u[kind] = c
    tfs = [resolve(t, ctx) for t in cfg.get("transforms") or []]
    ys = [u["y"] for u in good]
    ser = cfg.get("series", {})
    if ser.get("log1p"):  # log(1 + y) for non-negative targets; forecasts mapped back with expm1 (keeps the median)
        if any(float(y.values().min()) < 0 for y in ys):
            sys.exit("train_config.yaml: series.log1p needs non-negative targets")
        ys = [y.map(np.log1p) for y in ys]
    d_ = int(resolve(ser.get("diff"), ctx) or 0)  # model y_t - y_{t-d}; forecasts integrated back from the last d values
    tails = [y.values()[-d_:] for y in ys] if d_ else None
    if d_:
        ys = [y.diff(periods=d_) for y in ys]
    scales = [np.ones(y.n_components) for y in ys]
    if ser.get("mase_scale"):  # divide each series by its seasonal-naive MAE: every series weighs equally, as in MASE
        s_ = ctx["season"]
        for k, y in enumerate(ys):
            v = y.values()
            sc = np.nanmean(np.abs(v[s_:] - v[:-s_]), axis=0) if len(v) > s_ else np.ones(v.shape[1])
            scales[k] = np.where(np.isfinite(sc) & (sc > 0), sc, 1.0)
        ys = [y.with_values(y.all_values() / c[None, :, None]) for y, c in zip(ys, scales)]
    for t in tfs:
        ys = t.fit_transform(ys)
    if cfg.get("covariates", {}).get("static") and ys and ys[0].static_covariates is not None:
        ys = StaticCovariatesTransformer().fit_transform(ys)
    rolling = cfg.get("features", {}).get("rolling") or []
    if rolling:  # window statistics of the (transformed) target, added to the past covariates
        tr = [{"mode": "rolling", **f} for f in rolling]
        for u, y in zip(good, ys):
            r = y.window_transform(transforms=tr, keep_non_transformed=False)
            r = r.with_values(np.nan_to_num(r.all_values(copy=False))).with_static_covariates(None)
            u["past"] = r if u["past"] is None else u["past"].slice_intersect(r).stack(r.slice_intersect(u["past"]))
    if not ctx.get("inner"):
        params = search(spec, data, meta, ctx)
    preds = fit_predict(spec, good, ys, ctx, params) if good else []
    ens = cfg.get("ensemble") or {}
    val = None
    if ens.get("combine") in ("inverse_error", "best") and good and not ctx.get("inner"):  # error on the last windows
        val = holdout_score(spec, data, meta, ctx, params, int(ens.get("windows", 1)))
        print(f"{spec['class']}: validation {ctx['metric']} {val:.4f}", file=sys.stderr)
    for t in reversed(tfs):
        preds = t.inverse_transform(preds)
    preds = [p.with_values(p.all_values() * c[None, :, None]) for p, c in zip(preds, scales)]
    if d_:
        def integ(p, tail):
            v = p.all_values().copy()
            buf = np.concatenate([np.repeat(tail[:, :, None], v.shape[2], 2), v])
            for k in range(len(v)):
                buf[d_ + k] += buf[k]
            return p.with_values(buf[d_:])
        preds = [integ(p, t) for p, t in zip(preds, tails)]
    if ser.get("log1p"):
        preds = [p.map(np.expm1) for p in preds]
    out = {u["key"]: p.all_values(copy=False) for u, p in zip(good, preds)}  # (h, comps, samples)
    how = {u["key"]: "model" for u in good}
    for u in good:  # a model that returned NaN or inf for a series: that series gets the fallback forecast
        if not np.isfinite(out[u["key"]]).all():
            out[u["key"]], how[u["key"]] = fallback(u["y"], ctx, u["y"].n_components), "fallback: the model returned NaN or inf"
    for u in short:  # too short for this model (or no history): fallback forecast
        n_c = 1 if u["key"][1] is not None or len(targets) == 1 else len(targets)
        out[u["key"]] = fallback(u["y"], ctx, n_c)
        how[u["key"]] = ("fallback: no history" if u["y"] is None else
                         f"fallback: history {len(u['y'])} points, the model needs {min_len}")
    n_fb = sum(v != "model" for v in how.values())
    if n_fb:
        print(f"{spec['class']}: {n_fb} of {len(units)} series got the fallback forecast (methods.csv)", file=sys.stderr)
    return out, val, how


def run_grouped(spec, data, meta, ctx, wdir):
    """run_member on each group of series (series.group_by: a static column), or on all series at once."""
    col = ctx["cfg"].get("series", {}).get("group_by")
    if not col:
        return run_member(spec, data, meta, ctx)
    st = pd.read_csv(wdir / "static.csv")
    if col not in st:
        sys.exit(f"train_config.yaml: series.group_by {col!r} is not a column of static.csv")
    grp = dict(zip(st[meta["id_column"]].astype(str), st[col].astype(str)))
    out, how, vals = {}, {}, []
    for g in sorted(set(grp.get(i, "") for i in data)):
        o, v, hw = run_member(spec, {i: d for i, d in data.items() if grp.get(i, "") == g}, meta, ctx)
        out.update(o)
        how.update(hw)
        vals.append(v)
    print(f"{spec['class']}: {len(vals)} groups by {col}", file=sys.stderr)
    vals = [v for v in vals if v is not None]
    return out, (float(np.mean(vals)) if vals else None), how


def fallback(y, ctx, n_c):
    """Seasonal naive (last value when shorter than a season; 0 without history), shape (h, comps, 1)."""
    h = ctx["horizon"]
    if y is None:
        return np.zeros((h, n_c, 1))
    v = np.nan_to_num(y.values())
    k = ctx["season"] if len(v) >= ctx["season"] else 1
    return v[np.resize(np.arange(len(v) - k, len(v)), h)][:, :, None]


def main():
    wdir = Path(sys.argv[1])
    # RECIPE is a path from the current folder (the task folder: recipes/<family>.yaml, champion/recipe.yaml)
    cfg = yaml.safe_load(Path(os.environ.get("RECIPE") or HERE / "train_config.yaml").read_text()) or {}
    meta = json.loads((wdir / "task.json").read_text())
    seed_all(int(cfg.get("seed", 0)))
    h, s = meta["horizon"], max(1, meta["seasonality"])
    ctx = {"horizon": h, "season": s, "cfg": cfg, "metric": meta.get("metric") or "MASE"}
    idc, tsc, targets = meta["id_column"], meta["timestamp_column"], meta["target_columns"]
    t0 = time.time()
    data = load(wdir, meta, cfg)
    members = (cfg.get("ensemble") or {}).get("models") or [cfg["model"]]
    results, vals, hows = zip(*[run_grouped(m, data, meta, ctx, wdir) for m in members])
    pd.DataFrame([{"series": k[0], "target": k[1] or "", "member": m["class"], "method": v}
                  for m, how in zip(members, hows) for k, v in how.items()]).to_csv(wdir / "methods.csv", index=False)
    combine = (cfg.get("ensemble") or {}).get("combine", "mean")
    w = np.asarray((cfg.get("ensemble") or {}).get("weights") or [1.0] * len(members), float)
    if combine == "inverse_error":  # weights from each member's validation MASE
        w = 1.0 / np.maximum(np.asarray(vals, float), 1e-9)
    elif combine == "best":
        w = (np.arange(len(members)) == int(np.nanargmin(vals))).astype(float)
    qs = [q for q in meta.get("quantile_levels") or []]
    rows = []
    for i, d in data.items():
        cols = {}
        for j, t in enumerate(targets):
            pts, smp = [], []
            for r in results:
                a = r[(i, t)][:, 0, :] if (i, t) in r else r[(i, None)][:, j, :]
                pts.append(np.median(a, axis=1))
                smp.append(a)
            P = np.stack(pts)
            cols[t] = np.median(P, 0) if combine == "median" else (P * w[:, None]).sum(0) / w.sum()
            if cfg.get("series", {}).get("clip_nonneg", True) and d["y"] is not None and d["y"][t].values().min() >= 0:
                cols[t] = np.maximum(cols[t], 0)  # MASE never gets worse when a non-negative target is clipped
            S = np.concatenate(smp, axis=1)
            if S.shape[1] > 1 and qs:
                shift = cols[t] - np.median(S, axis=1)  # quantiles around the combined point forecast
                for q in qs:
                    cols[f"{t}|{q}"] = np.quantile(S, q, axis=1) + shift
        df = pd.DataFrame(cols)
        df.insert(0, tsc, d["fut_ts"][:h])
        df.insert(0, idc, i)
        rows.append(df)
    fc = pd.concat(rows, ignore_index=True)
    num = fc.columns.drop([idc, tsc])
    bad = int(fc[num].astype(float).replace([np.inf, -np.inf], np.nan).isna().to_numpy().sum())
    if bad:
        print(f"warning: {bad} forecast values were NaN or inf and were set to 0", file=sys.stderr)
    fc[num] = fc[num].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    fc.to_csv(wdir / "forecast.csv", index=False)
    print(f"forecast: {len(data)} series, {len(members)} model(s), {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
