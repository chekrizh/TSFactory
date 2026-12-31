"""Train from the recipe ($RECIPE, default train_config.yaml) and forecast one window: python kit/forecast.py WINDOW_DIR
(from the task folder)

Fixed pipeline (the recipe is the only thing that changes). WINDOW_DIR holds past.csv, future.csv, task.json and maybe
static.csv; this writes WINDOW_DIR/forecast.csv: id, timestamp, then per target T the point forecast `T` (median) and,
for probabilistic recipes, the quantiles `T|q`. Every model is fitted on this window's past only.
Everything in train_config.yaml is resolved generically against Darts, so any Darts model, transformer, likelihood,
torch loss or Lightning callback can be named by class. See train_config.yaml for the recipe format.
"""
import contextlib
import hashlib
import itertools
import json
import os
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import settings as task_settings
import yaml


def _die_with_parent(parent=os.getppid()):
    """A forecast whose caller is gone (validate.py, a stage, a shell: killed, crashed, its session restarted) is
    nobody's: it exits instead of running on as an orphan, holding memory and cores."""
    while True:
        time.sleep(5)
        if os.getppid() != parent:
            os._exit(1)


if os.getppid() != 1:
    import threading
    threading.Thread(target=_die_with_parent, daemon=True).start()

# settings.yaml of the task (cwd), or $TSF_CORES: the share validate.py gives each of the windows it runs side by side;
# set before the libraries read these variables
CORES = int(os.environ.get("TSF_CORES") or 0) or task_settings.load()["cores"]
if CORES:  # numpy's BLAS, LightGBM, XGBoost and torch take their thread counts from these at import
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = str(CORES)
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import logging

logging.disable(logging.WARNING)

import darts.models as dm
from darts import TimeSeries
from darts.dataprocessing import transformers as dt
from darts.dataprocessing.transformers import (
    MissingValuesFiller,
    Scaler,
    StaticCovariatesTransformer,
)
from darts.models.forecasting.forecasting_model import LocalForecastingModel
from darts.models.forecasting.torch_forecasting_model import TorchForecastingModel
from metrics import auto_windows, series_error, wmedian
from stages import combine as combine_stage
from stages import covariates as cov_stage
from stages import post as post_stage
from stages import steps
from stages import target as target_stage

HERE = Path(__file__).resolve().parent
# Rolling windows inside a window's past for ensemble weights and tuning: AutoGluon's rule, as for the validation
# windows (metrics.auto_windows: 5/3/2 by series count, capped by history), unless the recipe sets `windows`. With
# fewer than combine.MIN_WINDOWS (3) learnable windows, learned combining falls back to equal weights.


def namespaces():
    import torch.nn
    from darts.utils import likelihood_models
    from pytorch_lightning import callbacks

    import foundation_models  # pretrained models Darts does not have (Chronos-3, Toto-2, iAmTime, Timestral, ci-proto)
    spaces = [dm, foundation_models, dt, likelihood_models, torch.nn, callbacks]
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
    for c, a in (meta.get("availability") or {}).items():  # a past column published `lag` steps late: at t the model
        # sees its value at t - lag, the same in validation (full history) and in use (the last lag steps not yet out)
        if c in pastc:  # ponytail: shifts rows, assumes no missing rows in the grid; max_age / weekday rules if needed
            past[c] = past.groupby(idc)[c].shift(int(a["lag"]))
    own_start = cfg.get("series", {}).get("own_start", False)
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
    on_data = [(n, resolve(sp, {"season": season, "horizon": meta["horizon"]}))
               for n, sp in cov_steps(cfg) if n in cov_stage.ON_DATA]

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
        seen = p[targets].notna().any(axis=1).to_numpy().nonzero()[0] if p is not None else []
        # the target ends at its last observed value (its own end), never filled forward; only inner gaps are filled.
        # series.own_start: it starts at its first non-zero value (zeros before it: a store not yet open); all zeros: kept
        lit = (p[targets].fillna(0) != 0).any(axis=1).to_numpy().nonzero()[0] if own_start and p is not None else []
        y = to_ts(p.iloc[(lit[0] if len(lit) else 0):seen[-1] + 1], targets, i) if len(seen) else None
        # steps between the series' own end and the first forecast step: forecast that much further, keep the last h
        gap = max(len(pd.date_range(y.end_time(), f[tsc].iloc[0], freq=freq)) - 2, 0) if y is not None else 0
        cols = {"past": pastc, "future": known}
        if y is not None:
            for n, sp in on_data:  # covariate steps on this series' rows (stages/covariates.py)
                p, f, cols = cov_stage.ON_DATA[n](p, f, cols, sp, {"meta": meta})
        pc = to_ts(p, cols["past"], i) if cols["past"] and y is not None else None
        fc = None
        if cols["future"] and y is not None:
            both = pd.concat([p[[tsc] + cols["future"]], f[[tsc] + cols["future"]]]).drop_duplicates(tsc, keep="last")
            fc = to_ts(both.reset_index(drop=True), cols["future"], i)
            # held past the forecast's end (below): a series that ends early forecasts h + gap steps, and a torch
            # model rolls a whole output chunk past the horizon (Darts refuses covariates that end before it)
            # ponytail: a chunk that runs past the horizon also shapes its own first, kept steps from the held values;
            # exact only when output_chunk_length covers h + gap
        data[i] = {"y": y, "past": pc, "future": fc, "fut_ts": f[tsc].to_numpy(), "gap": gap}
    # a global model forecasts every series as far as the one that ends earliest: hold them all h + that gap further
    hold = meta["horizon"] + max([d["gap"] for d in data.values()] or [0])
    for d in data.values():
        if d["future"] is not None:
            d["future"] = d["future"].append_values(np.repeat(d["future"].all_values(copy=False)[-1:], hold, axis=0))
    return data


def cov_steps(cfg):
    return steps((cfg.get("covariates") or {}).get("steps"), {**cov_stage.ON_DATA, **cov_stage.ON_TARGET},
                 "covariates.steps")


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


@contextlib.contextmanager
def gpu_slot(model):
    """One of TSF_GPU_SLOTS places (default 1) on this machine's GPU, held while a torch model fits and predicts on
    cuda or mps: zero runs, checks and the agents' tries of every task take turns, so one cannot starve the others
    unseen. A CPU model takes none. Waiting is said once in the log, with what holds the GPU."""
    acc = ((getattr(model, "trainer_params", None) or {}).get("accelerator")
           if isinstance(model, TorchForecastingModel) else None)
    if acc not in ("mps", "cuda", "gpu"):
        yield
        return
    import fcntl
    root = Path(os.environ.get("TSF_HOME") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
                / "tsfactory") / "gpu"
    root.mkdir(parents=True, exist_ok=True)
    n = max(1, int(os.environ.get("TSF_GPU_SLOTS") or 1))
    said, t0 = False, time.time()
    with contextlib.ExitStack() as stack:  # closing a file releases its lock
        files = [stack.enter_context(open(root / f"slot-{i}.lock", "a+")) for i in range(n)]
        while True:
            for f in files:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if said:
                    print(f"GPU slot free after {time.time() - t0:.0f}s", flush=True)
                f.truncate(0)
                f.write(f"pid {os.getpid()} since {time.strftime('%H:%M:%S')} in {Path.cwd()}\n")
                f.flush()
                yield
                return
            if not said:
                held = "; ".join((f.seek(0) or f.read()).strip() or "?" for f in files)
                print(f"waiting for a GPU slot (TSF_GPU_SLOTS={len(files)}; held by: {held})", flush=True)
                said = True
            time.sleep(1)


def zero_models():
    zm = HERE / "zero_models.yaml"
    return yaml.safe_load(zm.read_text()) if zm.exists() else None


def zero_results():
    """(family, results.json) of this branch's zero run: zero/<family>/results.json, the family being the recipe's name
    (recipes/<family>.yaml in the task folder); else (None, {})."""
    rp = Path(os.environ.get("RECIPE") or "nonexistent")
    res = Path("zero") / rp.stem / "results.json"
    if rp.resolve().parent != Path("recipes").resolve() or not res.exists():
        return None, {}
    return rp.stem, json.loads(res.read_text())


def zero_failures():
    """(family, {model name: status}) of the models that failed in this branch's zero run; else (None, {})."""
    fam, res = zero_results()
    rows = res.get("models") or []
    return fam, {r["model"]: r["status"] for r in rows if str(r.get("status", "")).startswith("failed")}


def settings_check(spec):
    """Stop on a model the task's settings rule out (settings.yaml: non-commercial weights, slow, excluded), so a
    branch cannot bring it back, and on one that failed in this branch's zero run. Without zero_models.yaml beside
    this file (a champion copied elsewhere) no check."""
    zm = zero_models()
    if zm and (why := task_settings.refusal(spec, zm, task_settings.load())):
        sys.exit(f"{why}: this task's settings.yaml does not allow it")
    fam, failed = zero_failures()
    for name, status in failed.items():
        if zm and name in zm.get(fam, {}) and task_settings.matches(zm[fam][name], spec):
            sys.exit(f"{spec['class']} ({name}) failed in this family's zero run ({status}; zero/{fam}/RESULTS.md): "
                     "choose another model")


def make_model(spec, ctx, y=None):
    """y: the one series a local model is made for (fit_predict), or None."""
    p = resolve(dict(spec.get("params") or {}), ctx)
    settings_check(spec)
    cls = find_class(spec["class"])
    if y is not None and "season_mode" not in p and refuses_zeros(cls) and (y.all_values(copy=False) <= 0).any():
        from darts.utils.utils import SeasonalityMode
        p["season_mode"] = SeasonalityMode.ADDITIVE
    if isinstance(p.get("input_chunk_length"), list):  # foundation models take a (min, max) context range
        p["input_chunk_length"] = tuple(p["input_chunk_length"])
    if issubclass(cls, TorchForecastingModel):
        p["pl_trainer_kwargs"] = {"accelerator": device(ctx["cfg"]), "enable_progress_bar": False,
                                  "enable_model_summary": False, "logger": False, **p.get("pl_trainer_kwargs", {})}
    if cls.__name__ in ("RandomForestModel", "RandomForest"):  # sklearn's forest uses one core unless told; LightGBM,
        # XGBoost, CatBoost and torch take all cores by default, local models run per series in parallel (fit_predict)
        p.setdefault("n_jobs", int(ctx["cfg"].get("fit", {}).get("n_jobs") or CORES or -1))
    if cls.__name__ == "NaiveSeasonal":  # darts' default K=1 repeats the last value, not the last season
        p.setdefault("K", ctx["season"])
    if issubclass(cls, dm.SKLearnModel) and p.get("lags_future_covariates") is not None:
        p["lags_future_covariates"] = known_lags(p["lags_future_covariates"], int(p.get("output_chunk_length") or 1))
    if cls.__name__ == "CatBoostModel" and CORES:  # CatBoost takes all cores whatever OpenMP says
        p.setdefault("thread_count", CORES)
    if cls.__name__ == "CatBoostModel" and not p.get("multi_models", True):
        thin_catboost(p, ctx["season"])
    model = cls(**p)
    if isinstance(model, dm.StatsForecastModel):
        model.model.fit = KeepFitted(model, model.model.fit)
    return model


def refuses_zeros(cls):
    """Darts' Theta and FourTheta take multiplicative seasonality by default, which refuses a series with a zero or
    negative value ('Multiplicative seasonality is not appropriate for zero and negative values') and lost the run's
    every forecast. Such a series takes the additive mode, as statsforecast's Theta does and Darts' own FourTheta search
    (select_best_model); every other series keeps the multiplicative one, and a season_mode given in the recipe stays
    (test_theta_takes_additive_seasonality_on_a_series_with_zeros)."""
    import inspect

    from darts.utils.utils import SeasonalityMode
    mode = inspect.signature(cls.__init__).parameters.get("season_mode")  # Darts models: cls itself takes *args
    return mode is not None and mode.default is SeasonalityMode.MULTIPLICATIVE


class KeepFitted:
    """A statsforecast model's fit returns the fitted model, and that is not always the one it was called on: AutoCES
    fits a constant series as Naive and returns the Naive (its own rule, as its forecast does). Darts'
    StatsForecastModel drops what fit returned and predicts with the unfitted AutoCES ('AutoCES' object has no
    attribute 'model_'), which lost the forecast of every series of the run. Here Darts predicts with the model fit
    returned; on any other series fit returns the model itself and nothing changes (test_autoces_forecasts_a_constant_
    series). A class, not a closure, so the model still pickles."""

    def __init__(self, model, fit):
        self.model, self.fit = model, fit

    def __call__(self, *args, **kwargs):
        fitted = self.fit(*args, **kwargs)
        if fitted is not None and fitted is not self.model.model:
            self.model.model = fitted
        return fitted


def thin_path(lags, ocl, s):
    """A known-column window as known_lags gives it (multi_models false: lag ocl - 1 is the step's own day): the
    recipe's window around the own day and one season (s steps) before it kept in full (hourly known columns such as a
    load or wind forecast need every hour of the day before: thinning it cost 11% on epf_np), the days from the forecast
    date up to that at doubling gaps (2, 4, 8, ... steps before) and the first. A path no longer than that is kept."""
    if isinstance(lags, dict):
        return {k: thin_path(v, ocl, s) for k, v in lags.items()}
    first, edge = min(lags), ocl - 1 + min(lags) - s  # edge: one season before the window around the own day
    return sorted({lag for lag in lags if lag >= edge} | {edge - 2 ** j for j in range(1, 64) if edge - 2 ** j > first}
                  | {first})


def thin_catboost(p, s):
    """CatBoost only (its training time grows with the number of features; others keep every lag, Vlad 15.12):
    the known-column path thinned (thin_path); target and past-column lags stay in full (thinning them cost 9-13% on
    daily tasks, 16.12). Checked in test_forecast.py (test_catboost_lags_are_thinned)."""
    if p.get("lags_future_covariates") is not None:
        p["lags_future_covariates"] = thin_path(p["lags_future_covariates"], int(p.get("output_chunk_length") or 1),
                                            s)


def known_lags(lags, ocl):
    """A lag model's known-column window in the recipe is days around the forecast day: [-7..7] = a week before to a
    week after the day each step forecasts. Darts reads lag l relative to the chunk's first step (multi_models true)
    or to the day ocl - 1 steps before the step (multi_models false): the same numbers given to Darts as they are
    would be read up to ocl - 1 days early (a holiday on the wrong day). Given to Darts: range(first, ocl + last), in
    both modes every step sees first..last around its own day, and the days from the forecast date up to it. A dict
    (per column) maps each list. Checked in test_forecast.py (test_known_column_lands_on_its_own_day)."""
    if isinstance(lags, dict):
        return {k: known_lags(v, ocl) for k, v in lags.items()}
    lags = list(lags)
    return list(range(min(lags), ocl + max(lags)))


def group_ends(h):
    """Last steps of horizon_models groups: 1, 3, 7, 15, ... (each group twice the one before), and the horizon."""
    return [*(e for e in (2 ** i - 1 for i in range(1, h.bit_length() + 1)) if e < h), h]


def horizon_models(spec):
    """The member's horizon_models: one (default, one model for the whole horizon) or groups (one model per group of
    steps, fit_predict_groups). Lag models only. A branch keeps the way its family's zero run chose for lag models
    (zero/<family>/results.json horizon_models): the zero run picked it on the validation windows."""
    way = spec.get("horizon_models", "one")
    if way not in ("one", "groups"):
        sys.exit(f"recipe: horizon_models {way!r}: one or groups")
    if not issubclass(find_class(spec["class"]), dm.SKLearnModel):
        if way != "one":
            sys.exit(f"recipe: horizon_models groups is for lag models (LightGBMModel, XGBModel, ...), not {spec['class']}")
        return way
    fam, res = zero_results()
    if res.get("horizon_models") and way != res["horizon_models"]:
        sys.exit(f"recipe: horizon_models {way}: this family's zero run chose {res['horizon_models']} on the validation "
                 f"windows (zero/{fam}/RESULTS.md); a branch keeps it")
    return way


def fit_predict_groups(spec, units, ys, ctx):
    """horizon_models: groups. The group ending at step e (group_ends) is a model with output_chunk_length e: its
    target lags end e steps before the steps it gives (one model for the whole horizon: horizon steps before every
    step) and its known-column window reaches them. Each group gives its own steps of the forecast."""
    ends = group_ends(ctx["horizon"])
    full, vals = None, None
    for first, last in reversed(list(zip([1, *(e + 1 for e in ends[:-1])], ends))):
        sp = {**spec, "horizon_models": "one", "params": {**(spec.get("params") or {}), "output_chunk_length": last}}
        preds = fit_predict(sp, units, ys, {**ctx, "horizon": last})
        if full is None:  # the last group forecasts the whole horizon: the frame the others fill
            full, vals = preds, [p.all_values(copy=True) for p in preds]
            continue
        for v, p, u in zip(vals, preds, units):  # a series ending g steps early: its steps start at index g
            v[u["gap"] + first - 1:u["gap"] + last] = p.all_values(copy=False)[u["gap"] + first - 1:u["gap"] + last]
    return [p.with_values(v) for p, v in zip(full, vals)]


def covs(model, units, use):
    kw = {}
    if use.get("past", True) and model.supports_past_covariates and all(u["past"] is not None for u in units):
        kw["past_covariates"] = [u["past"] for u in units]
    if use.get("future", True) and model.supports_future_covariates and all(u["future"] is not None for u in units):
        kw["future_covariates"] = [u["future"] for u in units]
    return kw


KIND_ORDER = {"deterministic": 0, "forecast": 1, "as_of": 2}  # independent: the more exact future first


def full_rank_xreg(model):
    """Covariates linearly dependent on a series' history: statsforecast's AutoARIMA refuses them ('xreg is rank
    deficient'), which lost the model on the whole run; its ARIMA fits them with unidentified coefficients and an
    explosive forecast the guard replaces. Other models take them as they are."""
    return isinstance(model, dm.StatsForecastModel) and type(model.model).__name__ in ("AutoARIMA", "ARIMA")


def independent(c, y, kinds):
    """Covariates c of one series y for full_rank_xreg, less each column that on y's span is a linear combination of
    the intercept and the columns kept before it (a closed day and a planned closed day, equal on the history). Columns are
    tried by how exact their future is (known_dynamic_kind: deterministic, then forecast, then as_of, an estimate held
    from the cut; a column without a kind counts as deterministic), then in the task's order. A constant column stays (statsforecast drops it itself), and so do rows
    with a missing value out of the check, as statsforecast does. Every other c is returned as it is
    (test_autoarima_takes_known_columns_equal_on_the_history, test_independent_keeps_the_exact_future)."""
    v = c.slice_intersect(y).values(copy=False).astype(np.float64)
    v = v[~np.isnan(v).any(axis=1)]
    keep, base = set(), np.ones((len(v), 1))
    for j in sorted(range(v.shape[1]), key=lambda j: (KIND_ORDER.get(kinds.get(c.components[j]), 0), j)):
        col = v[:, j:j + 1]
        if np.ptp(col) == 0:
            keep.add(j)
        elif np.linalg.matrix_rank(np.hstack([base, col])) > base.shape[1]:
            keep.add(j)
            base = np.hstack([base, col])
    return c if len(keep) == v.shape[1] else c[[c.components[j] for j in sorted(keep)]]


def fit_predict(spec, units, ys, ctx):
    """Fit spec on the (transformed) target series ys and predict h steps; returns one TimeSeries per unit."""
    if spec.get("horizon_models", "one") == "groups":
        return fit_predict_groups(spec, units, ys, ctx)
    g = max([u["gap"] for u in units] or [0])  # a series whose target ends before the cut forecasts g steps more
    h, cfg = ctx["horizon"] + g, ctx["cfg"]  # sliced to the horizon in run_member
    use = cfg.get("covariates", {})
    ns = cfg.get("predict", {}).get("num_samples")  # default: local models their own point forecast, others 200
    model = make_model(spec, ctx)
    ns = int(ns) if ns else (1 if isinstance(model, LocalForecastingModel) else 200)
    if ns == 1 and isinstance(model, TorchForecastingModel) and getattr(model, "likelihood", None) is not None:
        ns = 200  # one sample of a torch likelihood is a random draw, not the median
    if isinstance(model, LocalForecastingModel):  # one model per series, fitted in parallel processes
        from joblib import Parallel, delayed

        def one(u, y):
            y = y.astype(np.float64)  # some local models (FourTheta) fail on float32
            m = make_model(spec, ctx, y)
            kw = {k: v[0] for k, v in covs(m, [u], use).items()}
            if full_rank_xreg(m):
                kw = {k: independent(v, y, ctx.get("known_kind") or {}) for k, v in kw.items()}
            m.fit(y, **kw)
            return m.predict(h, num_samples=ns if m.supports_probabilistic_prediction else 1, **kw)
        n_jobs = int(cfg.get("fit", {}).get("n_jobs") or CORES or os.cpu_count() or 1)
        return Parallel(n_jobs=n_jobs if len(ys) > 1 else 1)(delayed(one)(u, y) for u, y in zip(units, ys))
    kw = covs(model, units, use)
    if g and kw.get("past_covariates"):  # h + g steps beyond output_chunk_length need past covariates g steps past the
        # cut: they hold their value at the cut (known then); fit sees the series as they are
        kw = {**kw, "past_covariates": [p.append_values(np.repeat(p.all_values(copy=False)[-1:], g, axis=0))
                                        for p in kw["past_covariates"]]}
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
    if spec.get("flip") and not foundation(model):
        sys.exit(f"recipe: model.flip is for zero-shot foundation models, not {spec['class']} (fitted on x, it never "
                 "saw -x)")

    def predict(series):
        if ns > 1 and direct_quantiles(model):
            return quantile_samples(model.predict(h, series=series, predict_likelihood_parameters=True, **kw),
                                    model.likelihood.quantiles, series, ns, ctx)
        return model.predict(h, series=series, num_samples=ns if model.supports_probabilistic_prediction else 1, **kw)
    with gpu_slot(model):
        model.fit(**fit_kw)
        preds = predict(ys)
        if spec.get("flip"):  # the forecast of -x, mirrored and averaged with that of x (flip_mean)
            preds = [flip_mean(p, q) for p, q in zip(preds, predict([-y for y in ys]))]
    drop(model)
    return preds


def drop(model):
    """Free a torch model's module and trainer now: model, trainer and module hold each other, so without this every
    fit's copy of the weights (a pretrained model's: up to gigabytes) waits for the garbage collector (issue #25).
    Collected at once for a pretrained model only (a small trained net is not worth a collection per fit).
    foundation_models' backends stay loaded for the next fit (backend_for)."""
    if isinstance(model, TorchForecastingModel):
        model.model, model.trainer = None, None
        if foundation(model):
            import foundation_models
            foundation_models.free()


def flip_mean(p, q):
    """model.flip (zero_models.yaml TimesFM-2.5; Google's timesfm force_flip_invariance, on by default there): p the
    forecast of x, q that of -x, both of the transformed target the model sees, before the inverse target steps and
    post. Each sample (quantile, point) is (f(x) - f(-x)) / 2 with f(-x)'s order reversed, so its level k pairs with
    f(x)'s level 1 - k, as Google pairs its quantile heads; with one sample (a point) it is (f(x) - f(-x)) / 2."""
    a, b = p.all_values(copy=False), q.all_values(copy=False)
    return p.with_values((np.sort(a, axis=2) + np.sort(-b, axis=2)) / 2)


def foundation(model):
    from darts.models.forecasting.foundation_model import FoundationModel
    return isinstance(model, FoundationModel)


def direct_quantiles(model):
    """A foundation model with QuantileRegression: one forward pass gives its quantiles. Sampling would repeat the
    pass once per sample (Darts tiles the input num_samples times) and draw random points between the same quantiles."""
    from darts.utils.likelihood_models import QuantileRegression
    return foundation(model) and isinstance(getattr(model, "likelihood", None), QuantileRegression)


def quantile_samples(preds, levels, ys, ns, ctx):
    """Turn each predicted quantile series into ns samples at equal probability steps ((k + 0.5) / ns, ns made odd so
    the middle one is exactly 0.5), linear between the model's levels and held at the outer levels beyond them, as
    Darts' own sampling does, but without randomness; the rest of forecast.py reads them as ordinary samples."""
    levels = [float(q) for q in levels]  # Darts' column order: per component, the levels as the likelihood lists them
    order = np.argsort(levels)
    levels = [levels[i] for i in order]
    ns += 1 - ns % 2
    u = (np.arange(ns) + 0.5) / ns
    qs = [float(q) for q in ctx.get("quantile_levels") or []]
    out_of_grid = [q for q in qs if q < levels[0] or q > levels[-1]]
    if out_of_grid:
        print(f"forecast: quantile levels {out_of_grid} lie outside the model's {levels}: they take its outer level",
              file=sys.stderr)
    out = []
    for p, y in zip(preds, ys):
        v = p.all_values(copy=False)[:, :, 0].reshape(len(p), y.n_components, len(levels))[:, :, order]
        v = np.sort(v, axis=2)  # monotone in the level, so interpolation never crosses
        s = np.apply_along_axis(lambda r: np.interp(u, levels, r), 2, v)  # (h, comps, ns)
        out.append(TimeSeries.from_times_and_values(p.time_index, s.astype(y.dtype), columns=y.components,
                                                    static_covariates=y.static_covariates, hierarchy=y.hierarchy))
    return out


def hold_as_of(d, meta):
    """A history cut for an inner check, as validate.py cuts its windows: an as_of known column (known_dynamic_kind)
    keeps after the cut the value it had at the cut; a forecast column (a fact in history, someone's forecast at
    forecast time) gets its seasonal-naive forecast from the cut (the last season repeated), unless its
    known_forecast_source (or TSF_KNOWN_FUTURE) is actual. An archive source is seasonal-naive here: inner checks
    have no data/vintages.csv."""
    f, y = d.get("future"), d.get("y")
    kind = {c: k for c, k in (meta.get("known_dynamic_kind") or {}).items() if f is not None and c in f.components}
    src = meta.get("known_forecast_source") or {}
    kind = {c: k for c, k in kind.items()
            if k != "forecast" or (os.environ.get("TSF_KNOWN_FUTURE") or src.get(c, "naive")) != "actual"}
    if not any(k in ("as_of", "forecast") for k in kind.values()) or y is None:
        return d
    i, comps, v = f.get_index_at_point(y.end_time()), list(f.components), f.all_values().copy()
    s = max(1, int(meta.get("seasonality") or 1))
    for c, k in kind.items():
        j = comps.index(c)
        if k == "as_of":
            v[i + 1:, j, :] = v[i, j, :]
        elif k == "forecast":
            last = v[max(0, i + 1 - s):i + 1, j, :]  # the last season up to the cut
            v[i + 1:, j, :] = last[np.arange(len(v) - i - 1) % len(last)]
    return {**d, "future": f.with_values(v)}


def holdout_score(spec, data, meta, ctx, n_windows, step=None, store=None):
    """Mean task metric of spec over the last n_windows horizons of each series (rolling origins `step` apart, default
    one horizon). store: a list that gets every (series, window) forecast for the combine stage (stages/combine.py),
    fallback forecasts included (the final forecast uses them too).

    The whole member pipeline (log1p, diff, scaling, transforms, fit, back-transform) runs on the history cut before
    each window, and the forecast is scored on the original scale, as validate.py scores the final forecast."""
    h, s = ctx["horizon"], ctx["season"]
    lens = [len(d["y"]) for d in data.values() if d["y"] is not None]
    st = int(step or h)
    n_windows = auto_windows(lens, h, n_windows, st)  # None: AutoGluon's count; always capped by history
    scores = []
    for w in range(n_windows, 0, -1):
        cut = (w - 1) * st + h
        dw = {i: hold_as_of({**d, "y": d["y"][:-cut] if d["y"] is not None and len(d["y"]) > cut + s else None,
                             "gap": 0}, meta) for i, d in data.items()}
        out, _, how = run_member(spec, dw, meta, {**ctx, "inner": True})
        for (i, t), v in out.items():
            if dw[i]["y"] is None:  # too short for this window: no actual to score against
                continue
            y = data[i]["y"] if t is None else data[i]["y"][t]
            n0 = len(dw[i]["y"])
            yv = y.values()
            pt = np.median(v, 2)
            if store is not None and len(yv) >= n0 + h:
                ts = y.time_index[n0:n0 + h].to_numpy()
                for c in range(yv.shape[1]):
                    store.append({"key": (i, t if t is not None else y.components[c]), "w": -w, "ts": ts,
                                  "a": yv[n0:n0 + h, c], "f": pt[:, c], "b": combine_stage.baselines(yv[:n0, c], h, s),
                                  "scale": combine_stage.scale_of(yv[:n0, c], s)})
            if how[(i, t)] == "model":
                scores.append(series_error(ctx["metric"], yv[n0:n0 + h], pt, yv[:n0], s))
    return float(np.nanmean(scores)) if scores else np.inf


def run_member(spec, data, meta, ctx):
    cfg = ctx["cfg"]
    targets = meta["target_columns"]
    horizon_models(spec)
    probe = make_model(spec, ctx)
    joint = cfg.get("series", {}).get("joint_targets", False) and probe.supports_multivariate
    units = split_targets(data, targets, joint or len(targets) == 1)
    tsteps = [(n, resolve(sp, ctx)) for n, sp in steps(cfg.get("target"), target_stage.STEPS, "target")]
    csteps = [(n, resolve(sp, ctx)) for n, sp in cov_steps(cfg) if n in cov_stage.ON_TARGET]
    # darts' min_train_series_length is for training (context + horizon); a zero-shot foundation model is not trained on
    # the task, so it needs only its shortest context
    need = probe.min_input_chunk_length if foundation(probe) else getattr(probe, "min_train_series_length", 1)
    min_len = max(int(need or 1), 2) + target_stage.extra_length(tsteps)
    good = [u for u in units if u["y"] is not None and len(u["y"]) >= min_len]
    short = [u for u in units if u not in good]  # before good is copied below
    good = [dict(u, raw={"past": u["past"], "future": u["future"]}) for u in good]  # raw: unscaled, for target steps
    if cfg.get("covariates", {}).get("scale", True):  # covariates min-max scaled per series (torch models need it)
        for kind in ("past", "future"):
            if good and all(u[kind] is not None for u in good):
                for u, c in zip(good, Scaler().fit_transform([u[kind] for u in good])):
                    u[kind] = c
    if not good:  # no series long enough (an early window): nothing to fit, so no target or covariate step runs on
        tsteps, csteps = [], []  # an empty list (a fitted step, Scaler, fails on it); every series gets the fallback
    ys, states = [u["y"] for u in good], []
    for n, sp in tsteps:  # target transform (stages/target.py), inverted in reverse order below
        ys, st = target_stage.STEPS[n][0](ys, good, sp, ctx)
        states.append(st)
    if cfg.get("covariates", {}).get("static") and ys and ys[0].static_covariates is not None:
        ys = StaticCovariatesTransformer().fit_transform(ys)
    for n, sp in csteps:  # covariate steps that read the transformed target (stages/covariates.py)
        cov_stage.ON_TARGET[n](good, ys, sp, ctx)
    preds = fit_predict(spec, good, ys, ctx) if good else []
    ens = cfg.get("ensemble") or {}
    val = None
    if combine_stage.needs_store(ens) and good and not ctx.get("inner"):  # the member store on the inner windows
        val = []
        sc = holdout_score(spec, data, meta, ctx, ens.get("windows"), ens.get("step"), val)
        print(f"{spec['class']}: inner windows {ctx['metric']} {sc:.4f}", file=sys.stderr)
    for (n, sp), st in reversed(list(zip(tsteps, states))):
        preds = target_stage.STEPS[n][1](preds, st, sp, ctx)
    h = ctx["horizon"]
    out = {u["key"]: p.all_values(copy=False)[u["gap"]:u["gap"] + h] for u, p in zip(good, preds)}  # (h, comps, samples)
    how = {u["key"]: "model" for u in good}
    for u in good:  # guard: a forecast that is NaN, inf or explosive gets the fallback forecast
        why = guard(out[u["key"]], u["y"], ctx)
        if why:
            out[u["key"]], how[u["key"]] = fallback(u["y"], ctx, u["y"].n_components, u["gap"]), f"fallback: guard: {why}"
    for u in short:  # too short for this model (or no history): fallback forecast
        n_c = 1 if u["key"][1] is not None or len(targets) == 1 else len(targets)
        out[u["key"]] = fallback(u["y"], ctx, n_c, u.get("gap", 0))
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
    vals = [r for v in vals if v for r in v]  # one store over all groups: weights are global
    return out, (vals or None), how


def fallback(y, ctx, n_c, gap=0):
    """Seasonal naive (last value when shorter than a season; 0 without history), shape (h, comps, 1); gap: steps
    between the series' own end and the first forecast step."""
    h = ctx["horizon"]
    if y is None:
        return np.zeros((h, n_c, 1))
    v = np.nan_to_num(y.values())
    k = ctx["season"] if len(v) >= ctx["season"] else 1
    return v[np.resize(np.arange(len(v) - k, len(v)), h + gap)][gap:, :, None]


def guard(f, y, ctx):
    """Why the forecast f (h, comps, samples) of history y must not be used, or None. Always on (MENU.md, guard)."""
    if not np.isfinite(f).all():
        return "NaN or inf"
    k = ((ctx["cfg"].get("guard") or {}).get("max_ratio_to_last", 3))
    if y is None or not k:
        return None
    v = np.abs(y.values())
    ref = np.nanmax(v[-ctx["season"]:], axis=0)  # the last season's largest |value|; all zero there: the history's
    ref = np.where(ref > 0, ref, np.nanmax(v, axis=0))
    pt = np.abs(np.median(f, 2))
    if ((pt > k * ref[None, :]) & (ref[None, :] > 0)).any():
        return f"explosive: beyond {k} x the last season's largest |value| (guard.max_ratio_to_last)"
    return None


MEMBER_CACHE = {}  # (member position, origin) -> (what determines it, run_grouped's result); one slot each, so
# memory stays at members x origins


def member_key(spec, cfg):
    """What determines one member's forecast on a given origin, as JSON: its spec and every recipe section but tune,
    post, model, ensemble and blend (a section added later counts until it is excluded here). Of `ensemble` only what
    run_member reads: whether the member keeps its inner-window store (combine.needs_store: a learned combine, select,
    by_calendar, bias_correction) and that store's windows and step; not the combine itself (mean and median reuse one
    member, stacking does not reuse mean's, which has no store)."""
    ens = cfg.get("ensemble") or {}
    rest = {k: v for k, v in cfg.items() if k not in ("tune", "post", "model", "ensemble", "blend")}
    rest["ensemble"] = ({"store": True, "windows": ens.get("windows"), "step": ens.get("step")}
                        if combine_stage.needs_store(ens) else {"store": False})
    return json.dumps([spec, rest], sort_keys=True, default=str)


MEMBER_HITS = []  # members of this process answered from the disk cache (main's last line says how many)
DIGESTS = {}  # what the disk key hashes once per process: the environment, the kit, each window's input files


# the kit's own forecast.py is this process: a script that imports the kit (a free branch's) may change its data or
# functions before forecast.main(), and its code is not in the key, so it gets no disk cache
KIT_MAIN = Path(getattr(sys.modules["__main__"], "__file__", None) or "-").resolve() == Path(__file__).resolve()


def member_cache():
    """The member cache folder, or None: $TSF_MEMBER_CACHE (validate.py sets <tsf home>/cache/members for the windows
    it runs; unset or `off`: no disk cache, as forecast.py by hand and `tsf forecast` on new data), for the kit's own
    forecast.py only (KIT_MAIN)."""
    v = os.environ.get("TSF_MEMBER_CACHE")
    return Path(v) if KIT_MAIN and v and v != "off" else None


def once(name, make):
    if name not in DIGESTS:
        DIGESTS[name] = make()
    return DIGESTS[name]


def env_digest():
    """Python, the platform and every installed package with its version: a library upgrade refits."""
    import platform
    from importlib import metadata

    import torch
    pk = sorted(f"{d.metadata['Name']}=={d.version} {d.read_text('direct_url.json') or ''}"  # a git or local install
                for d in metadata.distributions() if d.metadata["Name"])
    threads = [f"{v}={os.environ.get(v, '')}" for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                       "VECLIB_MAXIMUM_THREADS")] + [str(torch.get_num_threads())]
    return hashlib.sha256("\n".join([sys.version, platform.platform(), platform.processor(), *threads, *pk]).encode()
                          ).hexdigest()


def kit_digest():
    """This kit's code and the task's settings.yaml, as the blend cache hashes them."""
    h = hashlib.sha256()
    files_hash(h, [p for p in list(HERE.glob("*.py")) + list(HERE.glob("stages/*.py"))], HERE)
    files_hash(h, [p for p in [Path("settings.yaml")] if p.exists()], Path("."))
    return h.hexdigest()


def window_digest(wdir):
    """Name and bytes of the window's input files (past.csv, future.csv, static.csv, task.json): its data, horizon,
    season, metric, quantile levels and column kinds."""
    h = hashlib.sha256()
    files_hash(h, [p for p in wdir.iterdir() if p.is_file() and p.name not in BLEND_OUT], wdir)
    return h.hexdigest()


def hub_digest():
    """Which weights the Hugging Face cache serves (its refs): weights published again under the same name refit."""
    try:
        from huggingface_hub import constants
        refs = [p for p in Path(constants.HF_HUB_CACHE).glob("models--*/refs/*") if p.is_file()]
    except (ImportError, OSError):
        return ""
    h = hashlib.sha256()
    files_hash(h, refs, Path(constants.HF_HUB_CACHE))
    return h.hexdigest()


def names_a_path(v):
    """A member parameter naming an existing file or folder (a checkpoint, work_dir): its content is not in the key."""
    if isinstance(v, dict):
        return any(names_a_path(x) for x in v.values())
    if isinstance(v, list):
        return any(names_a_path(x) for x in v)
    return isinstance(v, str) and len(v) > 1 and not v.startswith("$") and os.path.exists(v)


def member_disk_key(spec, cfg, origin, wdir):
    """The file of member spec on this origin of window wdir, or None when it is not cached. Its name hashes all that
    determines the forecast: member_key (the spec, the recipe sections it reads), the origin, the window's input files,
    the kit and settings.yaml, the installed packages, the device (CPU and GPU differ in the last digits), the cores
    it gets ($TSF_CORES moves a CPU torch model slightly), TSF_KNOWN_FUTURE (inner cuts read it) and, for a pretrained
    model, the Hugging Face refs. Not the member's position, post, tune, the combine or the other members, and no path:
    a reweighted, re-tuned or recombined ensemble, a later iteration and another copy of the task reuse it."""
    root = member_cache()
    if root is None or names_a_path(spec) or (cfg.get("tune") or {}).get("timeout"):  # tune.timeout: an instant
        return None  # cached candidate lets more candidates into the limit, so the choice would follow the cache
    cls = find_class(spec["class"])
    from darts.models.forecasting.foundation_model import FoundationModel
    h = hashlib.sha256(b"members-v1\0")
    for part in (member_key(spec, cfg), json.dumps(origin, default=str), once(("w", str(wdir)), lambda: window_digest(wdir)),
                 once("kit", kit_digest), once("env", env_digest), device(cfg),
                 os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", ""), os.environ.get("TSF_KNOWN_FUTURE", ""), str(CORES),
                 once("hub", hub_digest) if isinstance(cls, type) and issubclass(cls, FoundationModel) else ""):
        h.update(str(part).encode() + b"\0")
    return root / f"{h.hexdigest()}.pkl"


def room(folder):
    """Whether the disk holds another entry: at least $TSF_CACHE_FREE_GB (default 10) stay free, since validate.py
    trims the cache to TSF_CACHE_GB only after a run, and a run with many tune candidates may write a lot."""
    try:
        free_b = shutil.disk_usage(folder if folder.exists() else folder.parent).free
    except OSError:
        return True  # blend_cache_put finds out
    return free_b > float(os.environ.get("TSF_CACHE_FREE_GB") or 10) * 2**30


def cache_get(path):
    """The value stored at path, or None (no entry, a torn or foreign file). A hit marks the entry used (pruning)."""
    try:
        name, value = pd.read_pickle(path)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError, TypeError, AttributeError, ImportError):
        return None
    if name != path.name:
        return None
    with contextlib.suppress(OSError):
        os.utime(path)
    return value


def same(a, b):
    """Equal to the last bit (NaN equal to NaN): a cached member against a refit one (TSF_MEMBER_CACHE_VERIFY)."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, type(a)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        if a.dtype.kind in "mM":  # NaT equal to NaT
            a, b = a.view("i8"), b.view("i8") if isinstance(b, np.ndarray) and b.dtype == a.dtype else b
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
    return bool(a == b)


def cached_member(n, spec, data, meta, ctx, wdir):
    """run_grouped, reused when nothing that determines member n's forecast changed: its spec, the recipe sections it
    reads (member_key) and the origin (each series' cut). Within this process from memory; across processes (windows,
    iterations, the agent's tries, the gate) from the disk cache (member_disk_key) when $TSF_MEMBER_CACHE names one.
    A tune candidate that changes one member refits only that one. Each fit starts from the recipe's seed, so a reused
    forecast equals a refitted one. Settings and zero-run refusals are checked before a disk entry is used; an entry is
    written once, never replaced (a member that is not bit-for-bit repeatable keeps its first forecast).
    TSF_MEMBER_CACHE_READ=0: compute, and write what is missing; TSF_MEMBER_CACHE_VERIFY=1: compute on a hit too, and
    stop when the two differ."""
    cfg = ctx["cfg"]
    origin = tuple((i, None if d["y"] is None else (len(d["y"]), str(d["y"].end_time()))) for i, d in data.items())
    key, slot = member_key(spec, cfg), (n, origin, str(wdir))
    if slot in MEMBER_CACHE and MEMBER_CACHE[slot][0] == key:
        return MEMBER_CACHE[slot][1]
    path = member_disk_key(spec, cfg, origin, wdir)
    hit = None
    if path is not None and os.environ.get("TSF_MEMBER_CACHE_READ") != "0":
        horizon_models(spec)
        settings_check(spec)
        hit = cache_get(path)
    if hit is not None and os.environ.get("TSF_MEMBER_CACHE_VERIFY") != "1":
        MEMBER_HITS.append(spec["class"])
        MEMBER_CACHE[slot] = (key, hit)
        return hit
    seed_all(int(cfg.get("seed", 0)))
    MEMBER_CACHE[slot] = (key, run_grouped(spec, data, meta, ctx, wdir))
    if hit is not None and not same(hit, MEMBER_CACHE[slot][1]):
        sys.exit(f"member cache: {spec['class']} refit differs from its entry {path} (TSF_MEMBER_CACHE_VERIFY)")
    if path is not None and hit is None and not path.exists() and room(path.parent):
        blend_cache_put(path, (path.name, MEMBER_CACHE[slot][1]))
    return MEMBER_CACHE[slot][1]


def combine_all(cfg, data, meta, wdir):
    """The whole recipe on loaded data: every member, the ensemble, the post steps and the guard.
    Returns ({series id: {column: values}}, methods rows, member rows): with more than one member, each member's own
    point forecast (before combining and the post steps), for validate.py's check that the ensemble is not worse than
    all of them."""
    h, s = meta["horizon"], max(1, meta["seasonality"])
    ctx = {"horizon": h, "season": s, "cfg": cfg, "metric": meta.get("metric") or "MASE",
           "quantile_levels": meta.get("quantile_levels") or [], "known_kind": meta.get("known_dynamic_kind") or {}}
    targets = meta["target_columns"]
    members = (cfg.get("ensemble") or {}).get("models") or [cfg["model"]]
    results, vals, hows = zip(*[cached_member(n, m, data, meta, ctx, wdir) for n, m in enumerate(members)])
    methods = [{"series": k[0], "target": k[1] or "", "member": m["class"], "method": v}
               for m, how in zip(members, hows) for k, v in how.items()]
    ens = cfg.get("ensemble") or {}
    qs = [q for q in meta.get("quantile_levels") or []]
    psteps = [(n, resolve(sp, ctx)) for n, sp in steps(cfg.get("post", post_stage.DEFAULT), post_stage.STEPS, "post")]
    loss = np.square if ctx["metric"] in ("RMSE", "RMSSE") else np.abs
    comb = combine_stage.Combiner(ens, combine_stage.build(list(vals)) if combine_stage.needs_store(ens) else None,
                                  len(members), loss, h)
    out, mrows = {}, []
    for i, d in data.items():
        cols = {}
        for j, t in enumerate(targets):
            pts, smp = [], []
            for r in results:
                a = r[(i, t)][:, 0, :] if (i, t) in r else r[(i, None)][:, j, :]
                pts.append(np.median(a, axis=1))
                smp.append(a)
            hist = d["y"][t].values() if d["y"] is not None else None
            if len(pts) > 1:
                mrows += [{"id": i, "step": k, "target": t, "member": f"{n}:{m['class']}", "value": v}
                          for n, (m, p) in enumerate(zip(members, pts)) for k, v in enumerate(p)]
            cols[t] = comb.point(np.stack(pts), d["fut_ts"], combine_stage.scale_of(hist if hist is not None else [], s))
            for n, sp in psteps:  # forecast adjustment (stages/post.py)
                cols[t] = post_stage.STEPS[n](cols[t], hist, sp, {**ctx, "unit": d, "target": t})
            S = np.concatenate(smp, axis=1)
            why = guard(cols[t][:, None, None], d["y"][t] if d["y"] is not None else None, ctx)
            if why:  # the final forecast too: the fallback, without spread
                cols[t] = fallback(d["y"][t] if d["y"] is not None else None, ctx, 1, d["gap"])[:, 0, 0]
                S = np.repeat(cols[t][:, None], S.shape[1], 1)
                methods.append({"series": i, "target": t, "member": "final", "method": f"fallback: guard: {why}"})
            if why:
                smp = [S]
            if S.shape[1] > 1 and qs:  # ensemble.quantiles (stages/combine.py), pooled by default
                cols.update({f"{t}|{q}": v for q, v in combine_stage.quantiles(
                    ens, smp, cols[t], qs, comb.members() if not why else [0]).items()})
            elif qs:  # one sample (a point model, a fallback forecast): every quantile is the point forecast, so
                cols.update({f"{t}|{q}": cols[t] for q in qs})  # all series have the same columns (else NaN rows)
        out[i] = cols
    return out, methods, mrows


def set_path(cfg, path, value):
    """A copy of cfg with the recipe path a.b.0.c set to value (numbers index lists)."""
    import copy
    cfg = copy.deepcopy(cfg)
    *head, last = [int(k) if k.isdigit() else k for k in path.split(".")]
    node = cfg
    for k in head:
        node = node[k] if isinstance(node, list) else node.setdefault(k, {})
    node[last] = value
    return cfg


def tune_score(cfg, meta, wdir, n_windows, step=None):
    """The task metric of the whole recipe cfg on the last n_windows horizons of this window's past (rolling origins
    `step` apart, default one horizon): each origin cuts every series' history and forecasts from there; validation
    windows are never seen here."""
    h, s, metric = meta["horizon"], max(1, meta["seasonality"]), meta.get("metric") or "MASE"
    seed_all(int(cfg.get("seed", 0)))
    data = load(wdir, meta, cfg)
    lens = [len(d["y"]) for d in data.values() if d["y"] is not None]
    st = int(step or h)
    n_windows = auto_windows(lens, h, n_windows, st)  # None: AutoGluon's count; always capped by history
    scores = []
    for w in range(n_windows, 0, -1):
        cut = (w - 1) * st + h
        dw = {i: hold_as_of({**d, "y": d["y"][:-cut], "gap": 0,
                             "fut_ts": d["y"].time_index[len(d["y"]) - cut:][:h].to_numpy()}, meta)
              for i, d in data.items()
              if d["y"] is not None and len(d["y"]) > cut + s}
        out, _, _ = combine_all(cfg, dw, meta, wdir)
        for i, cols in out.items():
            for t in meta["target_columns"]:
                yv = data[i]["y"][t].values()[:, 0]
                n0 = len(dw[i]["y"])
                qs = {q: cols.get(f"{t}|{q}", cols[t]) for q in meta.get("quantile_levels") or []}  # no spread: the point
                scores.append(series_error(metric, yv[n0:n0 + h], cols[t], yv[:n0], s, qs))
    return float(np.nanmean(scores)) if scores else np.inf


def tune(cfg, meta, wdir):
    """cfg with the best values of `tune.space` (grid: every combination; optuna: TPE trials), by tune_score."""
    spec = cfg.get("tune") or {}
    space = spec.get("space") or {}
    if not space:
        return cfg
    method, nw, t0 = spec.get("method", "grid"), spec.get("windows"), time.time()
    # one value written without a list (trend: null, damped: false) is a one-value list, not an iterable to unpack
    # (None, a number) or a string to split into letters; optuna keeps its {low, high} ranges
    space = {k: v if isinstance(v, list) or (method == "optuna" and isinstance(v, dict)) else [v]
             for k, v in space.items()}
    tried = []

    def score(values):
        c = cfg
        for p, v in values.items():
            c = set_path(c, p, v)
        try:
            sc = tune_score(c, meta, wdir, nw, spec.get("step"))
        except (ValueError, RuntimeError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError) as e:
            print(f"tune: {values} failed: {type(e).__name__}: {e}", file=sys.stderr)  # an invalid candidate: skipped
            sc = np.inf
        tried.append((sc, values))
        print(f"tune: {values} -> {meta.get('metric') or 'MASE'} {sc:.4f} over up to {nw or 'AutoGluon-rule'} window(s)", file=sys.stderr)
        if len(tried) == 1:
            n = (np.prod([len(v) for v in space.values()]) if method == "grid" else int(spec.get("n_trials", 20)))
            print(f"tune: one candidate took {time.time() - t0:.0f}s; {n} candidates: about "
                  f"{(time.time() - t0) * n / 60:.1f} min per forecast window (x the validation windows)", file=sys.stderr)
        return sc

    if method == "grid":
        keys = list(space)
        for combo in itertools.product(*[space[k] for k in keys]):
            score(dict(zip(keys, combo)))
            if spec.get("timeout") and time.time() - t0 > float(spec["timeout"]):
                break
    elif method == "optuna":
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def suggest(trial, k, v):
            if isinstance(v, list):
                return trial.suggest_categorical(k, v)
            f = trial.suggest_int if v.get("int") else trial.suggest_float
            return f(k, v["low"], v["high"], log=bool(v.get("log")))
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=int(spec.get("seed", 0))))
        study.optimize(lambda tr: score({k: suggest(tr, k, v) for k, v in space.items()}),
                       n_trials=int(spec.get("n_trials", 20)), timeout=spec.get("timeout"))
    else:
        sys.exit(f"recipe: tune.method {method!r} unknown; grid or optuna")
    best = min(tried, key=lambda x: x[0])
    if not np.isfinite(best[0]):
        print("tune: every candidate failed; the recipe as written is used", file=sys.stderr)
        return cfg
    print(f"tune: best {best[1]} ({best[0]:.4f}), {len(tried)} candidates in {time.time() - t0:.0f}s", file=sys.stderr)
    for p, v in best[1].items():
        cfg = set_path(cfg, p, v)
    return cfg


def unknown_keys(cfg):
    """Recipe keys forecast.py does not read (a typo: `ensamble`, `seires.fill`): silently ignored, they would make a
    step look like what it is not. The known keys are train_config.yaml's, and `guard`."""
    tc = HERE / "train_config.yaml"
    if not tc.exists():  # champion/ (no kit beside it): its recipe passed this check when it was a branch's
        return []
    known = yaml.safe_load(tc.read_text())
    bad = [k for k in cfg if k not in known and k != "guard"]
    for sec in ("series", "covariates", "fit", "predict"):
        if isinstance(cfg.get(sec), dict):
            bad += [f"{sec}.{k}" for k in cfg[sec] if k not in known[sec]]
    return bad


def run_recipe(cfg, meta, wdir):
    """One recipe (not a blend) on one window: (forecast frame, methods rows, members rows)."""
    if bad := unknown_keys(cfg):
        sys.exit(f"recipe: unknown key(s) {', '.join(bad)}; every key is in kit/MENU.md")
    idc, tsc, h = meta["id_column"], meta["timestamp_column"], meta["horizon"]
    cfg = tune(cfg, meta, wdir)
    seed_all(int(cfg.get("seed", 0)))
    data = load(wdir, meta, cfg)
    out, methods, mrows = combine_all(cfg, data, meta, wdir)
    rows = []
    for i, cols in out.items():
        df = pd.DataFrame(cols)
        df.insert(0, tsc, data[i]["fut_ts"][:h])
        df.insert(0, idc, i)
        rows.append(df)
    return pd.concat(rows, ignore_index=True), methods, mrows


BLEND_OUT = {"forecast.csv", "methods.csv", "members.csv"}  # what forecast.py writes into a window: not an input


def files_hash(h, paths, root):
    for p in sorted(paths):
        h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes() + b"\0")


def blend_cache_get(m, base, wdir):
    """(cached (forecast, methods) or None, key) of one blend member on one window. A member's forecast depends only
    on its recipe or script folder, the window's input files, the task's settings and this kit's code: the key hashes
    all of them, so a reweighted or recombined blend reuses its members' forecasts across processes, windows and
    AutoHelix copies, and any change to a member, its data or the kit refits it. $TSF_BLEND_CACHE: the folder
    (default ~/.cache/tsfactory/blend); `off` turns the cache off."""
    root = os.environ.get("TSF_BLEND_CACHE") or str(Path.home() / ".cache/tsfactory/blend")
    if root == "off":
        return None, None
    src = base / (m.get("script") or m["recipe"])
    h = hashlib.sha256(src.name.encode())  # a script's folder may hold other members' scripts: which one runs
    files_hash(h, [src] if "recipe" in m else [p for p in src.parent.rglob("*") if p.is_file()
                                              and "__pycache__" not in p.parts], src.parent)
    files_hash(h, [p for p in wdir.iterdir() if p.is_file() and p.name not in BLEND_OUT], wdir)
    files_hash(h, [p for p in [Path("settings.yaml")] if p.exists()], Path("."))
    files_hash(h, [p for p in list(HERE.glob("*.py")) + list(HERE.glob("stages/*.py"))], HERE)
    key = Path(root) / f"{h.hexdigest()}.pkl"
    try:
        return pd.read_pickle(key), key
    except (OSError, EOFError, pickle.UnpicklingError):
        return None, key


def blend_cache_put(key, value):
    """Whole or not at all (another check may read it meanwhile); a folder it may not write (the agent's sandbox):
    no cache, no error."""
    if key is None:
        return
    tmp = key.with_suffix(f".{os.getpid()}.tmp")
    try:
        key.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle(value, tmp)
        os.replace(tmp, key)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink()  # a full disk leaves no half file


def blend_member(m, meta, wdir, base):
    """(forecast frame, methods rows) of one blend member on one window, from the cache when it holds it."""
    hit, key = blend_cache_get(m, base, wdir)
    if hit is not None:
        return hit
    if "script" in m:
        with tempfile.TemporaryDirectory() as tmp:
            tw = Path(tmp) / wdir.name
            shutil.copytree(wdir, tw)
            (tw / "forecast.csv").unlink(missing_ok=True)
            if subprocess.run([sys.executable, str(base / m["script"]), str(tw)], check=False).returncode:
                sys.exit(f"blend: member script {m['script']} failed")
            out = pd.read_csv(tw / "forecast.csv", parse_dates=[meta["timestamp_column"]]), []
    else:
        sub = yaml.safe_load((base / m["recipe"]).read_text()) or {}
        if "blend" in sub:
            sys.exit(f"blend: member {m['recipe']} is a blend itself; list its members instead")
        out = run_recipe(sub, meta, wdir)[:2]
    blend_cache_put(key, out)
    return out


def blend(cfg, meta, wdir, base):
    """`blend:` the weighted mean of its members' forecasts (`combine: median`: the weighted median, metrics.wmedian).
    A member is {recipe: path, weight} (run here, in this process, as a recipe of its own: its tune, its ensemble) or
    {script: path, weight} (`python path WINDOW_DIR` on a copy of the window, writing forecast.csv there); paths are
    relative to the blend file's folder. `by_horizon: [{steps: [a, b], weights: [..], combine: ..}]` sets other
    weights (one per member, in order) or another combine on steps a..b. Quantile columns are combined with the same
    weights when every member has the same ones; otherwise only the point forecast."""
    idc, tsc = meta["id_column"], meta["timestamp_column"]
    fcs, ws, methods = [], [], []
    for m in cfg["blend"]:
        fc, mth = blend_member(m, meta, wdir, base)
        if "recipe" in m:
            methods += [{**r, "member": f"{m['recipe']}:{r['member']}"} for r in mth]
        fcs.append(fc.astype({idc: str}).set_index([idc, tsc]))
        ws.append(float(m["weight"]))
    same = all(set(fc.columns) == set(fcs[0].columns) for fc in fcs)
    keep = list(fcs[0].columns) if same else meta["target_columns"]
    if not same:
        print("blend: the members' quantile columns differ; only the point forecast is blended", file=sys.stderr)
    idx = fcs[0].index
    P = np.stack([fc.reindex(idx)[keep].to_numpy(float) for fc in fcs])  # members x rows x columns
    if np.isnan(P).any():
        sys.exit("blend: the members forecast different series or timestamps")

    def mix(P, w, how):
        w = np.asarray(w, float)
        return wmedian(P, w) if how == "median" else np.tensordot(w / w.sum(), P, axes=1)

    out = mix(P, ws, cfg.get("combine"))
    step = pd.Series(1, index=idx).groupby(level=0, sort=False).cumsum().to_numpy()  # 1.. per series
    for seg in cfg.get("by_horizon") or []:
        m = (step >= seg["steps"][0]) & (step <= seg["steps"][1])
        out[m] = mix(P[:, m], seg.get("weights", ws), seg.get("combine", cfg.get("combine")))
    return pd.DataFrame(out, index=idx, columns=keep).reset_index(), methods


def main():
    wdir = Path(sys.argv[1])
    # RECIPE is a path from the current folder (the task folder: recipes/<family>.yaml, champion/recipe.yaml)
    rp = Path(os.environ.get("RECIPE") or HERE / "train_config.yaml")
    cfg = yaml.safe_load(rp.read_text()) or {}
    meta = json.loads((wdir / "task.json").read_text())
    idc, tsc = meta["id_column"], meta["timestamp_column"]
    t0 = time.time()
    mrows = []
    if "blend" in cfg:
        fc, methods = blend(cfg, meta, wdir, rp.parent)
        what = f"a blend of {len(cfg['blend'])} member(s)"
    else:
        fc, methods, mrows = run_recipe(cfg, meta, wdir)
        what = f"{len((cfg.get('ensemble') or {}).get('models') or [cfg['model']])} model(s)"
        if MEMBER_HITS:  # its time is not the models' fit time
            what += f", {len(MEMBER_HITS)} member forecast(s) from the member cache"
    if methods:  # none from a blend of script members only (their methods stay in their own copy of the window)
        pd.DataFrame(methods).to_csv(wdir / "methods.csv", index=False)
    if mrows:  # members' own forecasts (id, step 0.., target, member, value)
        pd.DataFrame(mrows).to_csv(wdir / "members.csv", index=False)
    if not np.isfinite(fc[fc.columns.drop([idc, tsc])].to_numpy(float)).all():  # the guard makes this impossible
        sys.exit("forecast.csv would hold NaN or inf: a bug in the guard, please report it")
    fc.to_csv(wdir / "forecast.csv", index=False)
    print(f"forecast: {fc[idc].nunique()} series, {what}, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
