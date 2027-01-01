"""Own check: the last V forecast windows before history_end, same horizon and step as the scored windows.

For each window it writes output/valid/wK/ (past.csv, future.csv, static.csv, task.json) exactly as a real forecast gets them,
runs `python forecast.py output/valid/wK`, checks forecast.csv and scores it with the task metric (`metric` in
task.json, default MASE; metrics.py), averaged over series and targets, then over windows. A series is in a window when
its future there is complete; short histories are kept (forecast.py gives them the fallback forecast). Series where the
metric is undefined are scored with metrics.fallback_error and reported apart, not mixed into the score.
Prints ##autohelix[valid_score=N] and writes output/valid_results.json (also the seasonal naive score on the same
windows, the spread over windows, error by horizon third, the passport's validation.horizon_groups and extra_metrics,
the 20 worst series, fallback forecasts per window), and output/pool.csv: every window's forecast and actual per
series, step and target (kit/pool.py blends the forecasts of every attempt; it rebuilds each series' history from the
`cut` column and data/history.csv, as the metric needs it).
Windows: kit/validation_windows.py chooses them (the `validation` section of settings.yaml; default the last 13, one
horizon apart, the last ending at history_end; task.json validation.cutoffs when the request fixed them). The score is
the mean over windows, weighted when the settings weight recent windows.
Windows at once: settings.yaml parallel_windows ($TSF_PARALLEL_WINDOWS overrides it; default from this machine: the
first window alone, then as many as half the cores and half the free memory hold at its peak).
With more, each forecast.py gets cores // parallel_windows cores ($TSF_CORES), its output is shown when its window is
scored, the windows are scored in date order as before, and one failed window stops the others.
Usage: python kit/validate.py [--windows N] [--inner]   (from the task folder)      (N: only the last N windows)
$FORECAST: the forecasting script to run instead of kit/forecast.py (a free branch's FOLDER/forecast.py, same contract:
`python SCRIPT WINDOW_DIR` writes WINDOW_DIR/forecast.csv); a path from the task folder. Without it, kit/forecast.py
with $RECIPE.
The full check runs only under AutoHelix ($AUTOHELIX_CALL, set for gates and observe entries, not for the agent) or
the zero run, so the agent cannot choose between its own variants on the validation windows; `--windows 1` (timing,
smoke test) always runs.
--inner (the agent's own scoring, always runs): the agent's windows (validation_windows.py; default AutoGluon's 5/3/2,
the last of the checks' windows). Writes output/inner/, prints the score and the summary, but no ##autohelix marker and
no output/valid_results.json.
"""
import argparse
import contextlib
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent  # kit/; data/, output/ and the recipe are relative to the task folder (cwd)

import numpy as np
import pandas as pd
import psutil
import settings
import validation_windows
import yaml
from baselines import BASELINES, seasonal_naive, simple_forecasts
from metrics import MOVE_MIN, QUANTILE_METRICS, fallback_error, series_error
from pandas.tseries.frequencies import to_offset

meta = json.loads(Path("data/task.json").read_text())
idc, tsc, h, s = meta["id_column"], meta["timestamp_column"], meta["horizon"], max(1, meta["seasonality"])
targets, known = meta["target_columns"], meta["known_dynamic_columns"]
metric = meta.get("metric") or "MASE"
qlevels = list(meta.get("quantile_levels") or [])  # WQL and SQL score these columns (`T|q`) of forecast.csv
ap = argparse.ArgumentParser()
if os.environ.get("TSF_AGENT_SHELL"):  # set in the agent's sandboxed shell (cli.sandbox_settings): no workers, no GPU
    sys.exit("validate.py does not run in your shell (its sandbox has no worker processes and no GPU, so a try would "
             "be several times slower): score with the `score` tool (mcp__tsf__score) instead, e.g. "
             '{"recipe": "recipes/<family>.yaml"}, {"folder": "<free folder>"}, or add "windows": 1 for timing')
ap.add_argument("--windows", type=int, help="use only the last N windows")
ap.add_argument("--inner", action="store_true", help="the agent's windows (validation_windows.py)")
one_window, inner = ap.parse_args().windows == 1, ap.parse_args().inner
if not one_window and not inner and not os.environ.get("AUTOHELIX_CALL"):  # as AutoHelix's soft hold-out (docs/concepts.md)
    sys.exit("the full validation runs only in AutoHelix's checks after each iteration (or the zero run); "
             "`--windows 1` is for timing and smoke tests; score your variants with `--inner`")

hist = pd.read_csv("data/history.csv", parse_dates=[tsc])
hist[idc] = hist[idc].astype(str)
static = Path("data/static.csv")
step = to_offset(meta["freq"])
end = pd.Timestamp(meta["history_end"])
pub_meta = {k: v for k, v in meta.items() if k not in ("history_end", "validation")}  # what forecast.py gets on new data
out = Path("output/inner" if inner else "output/valid")
shutil.rmtree(out, ignore_errors=True)
inner or Path("output/pool.csv").unlink(missing_ok=True)  # never a stale pool.csv beside a failed check
pool = []  # per window: forecast and actual of every (series, step, target), for kit/pool.py
scores, naive_scores, by_step, per_series, t_total = [], [], [], {}, 0.0
unscored, fb_errs, fb_forecasts, incomplete, n_forecasts = {}, [], {}, {}, 0
base_scores = {b: [] for b in BASELINES}
groups = [tuple(g) for g in (meta.get("validation") or {}).get("horizon_groups") or []]  # [first, last] steps, 1-based
extras = list(meta.get("extra_metrics") or [])  # reported, never gated
group_scores, extra_scores = {g: [] for g in groups}, {x: [] for x in extras}
member_scores = {}  # ensemble member -> its own score per window (members.csv)
scales = {}  # (window, series, target) -> MASE scale of the history before the cut: forecast_changed measures with it
signed = [0.0, 0.0]  # sum of (forecast - actual) and of |actual| over scored series: the bias, shown, never gated


as_of = [c for c, k in (meta.get("known_dynamic_kind") or {}).items() if k == "as_of" and c in known]
# forecast columns: a fact in history, someone's forecast for the horizon at forecast time (weather, a plan). What a
# window gives them is task.json known_forecast_source, per column, chosen with the person: naive (default: the
# column's seasonal-naive forecast from the cut, the lower bound of a real forecast), archive (the latest of their past
# forecasts issued by the cut, data/vintages.csv; seasonal-naive where none) or actual (their actual future, the upper
# bound: the person's explicit choice, e.g. a benchmark that hands the actual future). TSF_KNOWN_FUTURE=naive|actual
# (zero_run.py, the other bound) overrides it for every forecast column.
fcols = [c for c, k in (meta.get("known_dynamic_kind") or {}).items() if k == "forecast" and c in known]
fsrc = {c: os.environ.get("TSF_KNOWN_FUTURE") or (meta.get("known_forecast_source") or {}).get(c, "naive")
        for c in fcols}
vint = Path("data/vintages.csv")  # optional: past issues of as_of / forecast columns (id, timestamp, issued, <columns>)
vint = pd.read_csv(vint, parse_dates=[tsc, "issued"]).astype({idc: str}) if vint.exists() else None
try:
    wplan = validation_windows.plan(Path("."), "agent" if inner else "checks", meta, hist)
except (ValueError, OSError, AttributeError) as e:  # settings it cannot honour, or a broken own function
    sys.exit(f"validation windows: {e}")
cuts, wts = wplan["cuts"], wplan["weights"]
if wplan["short"]:  # never silent: fewer windows than the settings ask for
    print(f"VALIDATION WINDOWS: {wplan['short']}", flush=True)
if inner:
    need = max(2 * h + 1, 10)  # validation_windows.max_windows: points a series needs before its first window
    if not hist[hist[tsc] <= cuts[0]].groupby(idc)[targets].count().max(axis=1).max() >= need:  # NaN: no rows
        sys.exit(f"the history is too short for the agent's windows: no series has {need} points before {cuts[0]}, "
                 "the first cut (settings.yaml validation.agent)")
if ap.parse_args().windows:
    cuts = cuts[-ap.parse_args().windows:]
    wts = None if wts is None or len(cuts) < 2 else list(np.asarray(wts[-len(cuts):]) / sum(wts[-len(cuts):]))
n_win = len(cuts)


def wmean(v):
    """The mean over windows: plain, or weighted by the plan's window weights (windows where v is nan left out)."""
    v = np.asarray(v, float)
    if wts is None:
        return float(np.mean(v))
    ok = np.isfinite(v)
    return float(np.average(v[ok], weights=np.asarray(wts)[ok])) if ok.any() else float("nan")


def prepare(k, cut):
    """Window wK's folder (past.csv, future.csv, static.csv, task.json), as a real forecast gets them."""
    stop = cut + h * step
    past = hist[hist[tsc] <= cut]
    fut = hist[(hist[tsc] > cut) & (hist[tsc] <= stop)]
    n_fut = fut.groupby(idc).size()
    ids = [i for i in past[idc].unique() if n_fut.get(i, 0) == h]  # a window scores only complete futures
    incomplete[f"w{k}"] = int(past[idc].nunique() - len(ids))
    past, fut = past[past[idc].isin(ids)], fut[fut[idc].isin(ids)]
    wd = out / f"w{k}"
    wd.mkdir(parents=True)
    past.to_csv(wd / "past.csv", index=False)
    fut = fut.copy()
    for c in as_of:  # an estimate known at forecast time: the window gets what was known at its cut, not the actual:
        # the latest issue at the cut from data/vintages.csv, else the value at the cut held flat
        held = fut[idc].map(past.dropna(subset=[c]).groupby(idc)[c].last())
        if vint is not None and c in vint:
            v = vint[vint.issued <= cut].dropna(subset=[c]).sort_values("issued").groupby([idc, tsc])[c].last()
            held = pd.Series(pd.MultiIndex.from_frame(fut[[idc, tsc]]).map(v), index=fut.index).fillna(held)
        fut[c] = held
    for c in [c for c in fcols if fsrc[c] != "actual"]:
        sn = seasonal_naive(past, fut, c, idc, max(1, int(meta.get("seasonality") or 1)))
        if fsrc[c] == "archive" and vint is not None and c in vint:
            v = vint[vint.issued <= cut].dropna(subset=[c]).sort_values("issued").groupby([idc, tsc])[c].last()
            sn = pd.Series(pd.MultiIndex.from_frame(fut[[idc, tsc]]).map(v), index=fut.index).fillna(sn)
        fut[c] = sn
    fut[[idc, tsc] + known].to_csv(wd / "future.csv", index=False)
    if static.exists():
        st = pd.read_csv(static)
        st[st[idc].astype(str).isin(ids)].to_csv(wd / "static.csv", index=False)
    (wd / "task.json").write_text(json.dumps(pub_meta, indent=2))
    return {"k": k, "cut": cut, "past": past, "fut": fut, "ids": ids, "wd": wd}


def score_window(w):
    """Score window w's forecast.csv into the run's lists (called in cuts order, whatever order the windows end in)."""
    global n_forecasts
    k, cut, past, fut, ids, wd = w["k"], w["cut"], w["past"], w["fut"], w["ids"], w["wd"]
    fc = pd.read_csv(wd / "forecast.csv", parse_dates=[tsc])
    fc[idc] = fc[idc].astype(str)
    if len(fc) != len(fut):
        sys.exit(f"w{k}: forecast.csv has {len(fc)} rows, future.csv has {len(fut)}")
    m = fut[[idc, tsc] + targets].merge(fc, on=[idc, tsc], how="left", suffixes=("", "_fc"))
    errs, nerrs, berrs = [], [], {b: [] for b in BASELINES}
    gerrs, xerrs = {g: [] for g in groups}, {x: [] for x in extras}
    pg = dict(tuple(past.groupby(idc, sort=False)))
    ms = m.sort_values([idc, tsc], kind="stable")
    for t in targets:
        if f"{t}_fc" in ms:
            pool.append(pd.DataFrame({"window": f"w{k}", "cut": cut, "id": ms[idc], "timestamp": ms[tsc],
                                      "step": ms.groupby(idc).cumcount() + 1, "target": t, "actual": ms[t],
                                      "forecast": ms[f"{t}_fc"],
                                      **{f"forecast|{q}": ms[f"{t}|{q}"] for q in qlevels if f"{t}|{q}" in ms},
                                      **({"window_weight": wts[n_win - k]} if wts else {})}))
        col = f"{t}_fc" if f"{t}_fc" in m else None
        if col is None or m[col].isna().any() or not np.isfinite(m[col].to_numpy(float)).all():
            sys.exit(f"w{k}: forecast.csv lacks values for target {t} on some rows (missing column, NaN or inf)")
        for i, g in m.groupby(idc, sort=False):
            y = pg[i][t].to_numpy(float)
            a, f = g[t].to_numpy(float), g[col].to_numpy(float)
            scales[(f"w{k}", str(i), t)] = float(np.nanmean(np.abs(y[s:] - y[:-s]))) if len(y) > s else float("nan")
            qf = None
            if metric in QUANTILE_METRICS:
                if missing := [q for q in qlevels if f"{t}|{q}" not in g]:
                    sys.exit(f"w{k}: {metric} needs the quantile columns {[f'{t}|{q}' for q in missing]} in forecast.csv: "
                             "use a probabilistic recipe (MENU.md) or another metric")
                qf = {q: g[f"{t}|{q}"].to_numpy(float) for q in qlevels}
            e = series_error(metric, a, f, y, s, qf)
            name = f"{i}/{t}" if len(targets) > 1 else i
            if not np.isfinite(e):  # metric undefined here (e.g. MASE on a constant history): scored apart
                fb_errs.append(fallback_error(a, f, y))
                unscored.setdefault(name, []).append(round(fb_errs[-1], 4))
                continue
            errs.append(e)
            for a0, b0 in groups:  # the same series scored on a group of steps only
                gerrs[(a0, b0)].append(series_error(metric, a[a0 - 1:b0], f[a0 - 1:b0], y, s,
                                                    {q: v[a0 - 1:b0] for q, v in qf.items()} if qf else None))
            for x in extras:
                xerrs[x].append(series_error(x, a, f, y, s))
            signed[0] += float(np.nansum(f - a))
            signed[1] += float(np.nansum(np.abs(a)))
            for b, fb in simple_forecasts(y, h, s).items():  # the simple baselines on the same series and window
                berrs[b].append(series_error(metric, a, fb, y, s, {q: fb for q in qlevels} if qf is not None else None))
            nerrs.append(berrs["seasonal_naive"][-1])
            by_step.append(np.abs(a - f) * (e / max(np.nanmean(np.abs(a - f)), 1e-12)))  # step errors in metric units
            per_series.setdefault(name, []).append(e)
    if not errs:  # nothing to average: a score would be NaN and every comparison with it meaningless
        sys.exit(f"w{k}: {metric} is undefined on every series of this window (e.g. constant histories); "
                 "choose another metric in the passport (MAE, RMSE, WAPE)")
    scores.append(float(np.nanmean(errs)))
    naive_scores.append(float(np.nanmean(nerrs)))
    for g in groups:
        group_scores[g].append(float(np.nanmean(gerrs[g])))
    for x in extras:
        extra_scores[x].append(float(np.nanmean(xerrs[x])) if np.isfinite(xerrs[x]).any() else float("nan"))
    for b in BASELINES:
        base_scores[b].append(float(np.nanmean(berrs[b])))
    mem = wd / "members.csv"
    if mem.exists() and metric not in QUANTILE_METRICS:  # an ensemble: each member's own score on this window, for the anomaly check
        mem = pd.read_csv(mem).astype({"id": str})
        for (name_, t), g in mem.groupby(["member", "target"], sort=False):
            g = g.sort_values("step")
            fa = dict(tuple(fut.sort_values(tsc).groupby(idc, sort=False)))
            es = [series_error(metric, fa[i][t].to_numpy(float), gi.value.to_numpy(float),
                               pg[i][t].to_numpy(float), s) for i, gi in g.groupby("id", sort=False) if i in fa]
            member_scores.setdefault(name_, []).append(float(np.nanmean(es)))
    mf = wd / "methods.csv"
    if mf.exists():
        mm = pd.read_csv(mf)
        fb_forecasts[f"w{k}"] = int((mm["method"] != "model").sum())
        n_forecasts += len(mm)
    print(f"window w{k}: forecast from {cut + step}, {len(ids)} series, {metric} {scores[-1]:.4f} "
          f"(seasonal naive {naive_scores[-1]:.4f})", flush=True)


def tuned_with_timeout(path):
    """Whether the recipe (or a blend member's recipe) tunes with a time limit: `tune: {timeout: ...}`."""
    try:
        cfg = yaml.safe_load(Path(path).read_text()) or {}
    except (OSError, yaml.YAMLError):
        return False
    subs = [Path(path).parent / m["recipe"] for m in cfg.get("blend") or [] if isinstance(m, dict) and "recipe" in m]
    return bool((cfg.get("tune") or {}).get("timeout")) or any(tuned_with_timeout(p) for p in subs)


# Windows at once: settings.yaml parallel_windows ($TSF_PARALLEL_WINDOWS overrides); 1 = one after another; null =
# from this machine: the first window alone, then as many as the cores and the memory hold (fit_workers). With more
# than 1, each forecast.py gets its share of the cores ($TSF_CORES, which forecast.py reads before its libraries).
cores = settings.load()["cores"] or os.cpu_count() or 1
fixed = os.environ.get("TSF_PARALLEL_WINDOWS") or settings.load()["parallel_windows"]
workers = max(1, min(n_win, int(fixed))) if fixed else 1


def fit_workers():
    """Windows at once after the first one: at most half the cores, and as many as fit in half the free memory at
    the first window's peak (its forecast.py's resident size)."""
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    by_memory = int(psutil.virtual_memory().available / 2 // max(peak, 1))
    return max(1, min(n_win - 1, cores // 2, by_memory)), peak


def side_by_side():
    print(f"{workers} windows at once, {max(1, cores // workers)} core(s) each", flush=True)
    if not os.environ.get("FORECAST") and tuned_with_timeout(os.environ.get("RECIPE") or HERE / "train_config.yaml"):
        print("WARNING: the recipe tunes with a time limit (tune.timeout): windows run side by side are slower, so "
              "they may try fewer candidates than one by one, and the score may differ", flush=True)


workers > 1 and side_by_side()
running = {}  # window index -> (process, its output file or None, start time)
signal.signal(signal.SIGTERM, lambda *_: (stop_all(), sys.exit(143)))  # no orphan forecast.py on a timeout


def stop_all():
    for proc, _, _ in running.values():
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
    for proc, _, _ in running.values():
        proc.wait()


# Member cache (forecast.py cached_member): every window's member forecasts are kept in <tsf home>/cache/members, so
# a check after a step that left the members as they were (post, combine, their tuning), the gate's window, the
# agent's tries and the zero run's models are not refitted. Outside the task and its agent copies, which the agent's
# sandbox cannot read: an entry is a validation window's forecast. $TSF_MEMBER_CACHE: another folder, or `off`.
# `tsf reproduce` never reads it (it must refit to prove anything). TSF_CACHE_GB (default 20): the oldest-used entries
# go when it is larger.
TSF_HOME = Path(os.environ.get("TSF_HOME") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
                / "tsfactory")
MEMBER_CACHE = ("off" if os.environ.get("AUTOHELIX_CALL") == "tsf-reproduce" else
                os.environ.get("TSF_MEMBER_CACHE") or str(TSF_HOME / "cache" / "members"))


def prune(root, gb):
    """Oldest-used entries out until the folder is under 80 % of gb, once it is over gb."""
    files = []
    for p in Path(root).glob("*.*"):  # entries, and a .tmp an interrupted write left
        with contextlib.suppress(OSError):  # another check prunes the same folder
            st = p.stat()
            if p.suffix == ".tmp" and time.time() - st.st_mtime > 3600:
                p.unlink()
            elif p.suffix == ".pkl":
                files.append((st.st_mtime, st.st_size, p))
    files.sort()
    total = sum(sz for _, sz, _ in files)
    if total <= gb * 2**30:
        return
    for _, sz, p in files:
        if total <= 0.8 * gb * 2**30:
            break
        with contextlib.suppress(OSError):
            p.unlink()
            total -= sz


def launch(i):
    w = prepare(n_win - i, cuts[i])
    # one window at a time: its output goes straight to ours, as before; side by side: kept apart, shown in order
    log = tempfile.TemporaryFile() if workers > 1 else None  # noqa: SIM115 - closed by show()
    env = {**os.environ, "TSF_MEMBER_CACHE": MEMBER_CACHE}
    if workers > 1:
        env["TSF_CORES"] = str(max(1, cores // workers))
    if i == 0 and not fixed and n_win > 1:  # its peak memory sets the windows at once (fit_workers): computed, not read
        env["TSF_MEMBER_CACHE_READ"] = "0"
    proc = subprocess.Popen([sys.executable, os.environ.get("FORECAST") or str(HERE / "forecast.py"), str(w["wd"])],
                            env=env, stdout=log, stderr=subprocess.STDOUT if log else None)
    running[i] = (proc, log, time.time())
    return w


def show(log):
    if log:
        log.seek(0)
        sys.stdout.write(log.read().decode(errors="replace"))
        sys.stdout.flush()
        log.close()


t_clock = time.time()  # forecast_seconds sums the windows' own times: with windows side by side, more than this
windows, ended, nxt = {}, {}, 0  # prepared windows, ended ones (index -> its output file), next to launch
try:
    for i in range(n_win):  # scored in cuts order: per_window, the weights wts[n_win - k] and noise_check rely on it
        while i not in ended:
            while nxt < n_win and len(running) < workers:
                windows[nxt] = launch(nxt)
                nxt += 1
            for j, (proc, log, t0) in list(running.items()):
                if proc.poll() is None:
                    continue
                del running[j]
                t_total += time.time() - t0
                if proc.returncode:
                    stop_all()
                    show(log)
                    sys.exit(f"forecast.py failed on validation window w{n_win - j} (exit {proc.returncode})")
                ended[j] = log
                if not fixed and len(ended) == 1 and nxt < n_win:  # the first window has shown what one takes
                    workers, peak = fit_workers()
                    print(f"one window took {peak / 2**30:.1f} GB at its peak", flush=True)
                    workers > 1 and side_by_side()
            if i not in ended:
                time.sleep(0.05)
        show(ended.pop(i))
        score_window(windows.pop(i))
finally:
    stop_all()  # a window that failed to score leaves no forecast.py running
t_clock = time.time() - t_clock
if MEMBER_CACHE != "off":
    prune(MEMBER_CACHE, float(os.environ.get("TSF_CACHE_GB") or 20))

score = wmean(scores)


def skill(ref):
    """1 - score/ref; None when ref is 0 or not finite (a perfect or undefined baseline has no ratio)."""
    return round(1 - score / ref, 4) if np.isfinite(ref) and ref > 0 else None


bases = {b: round(wmean(v), 6) for b, v in base_scores.items()}
best_base = min(bases, key=bases.get)


def anomalies():
    """Scores that mean something is broken, not merely worse (each with its likely cause)."""
    found = []
    bias = signed[0] / signed[1] if signed[1] else 0.0
    if bias < -0.8:
        found.append(f"the forecasts are near zero ({bias:+.0%} of the actual level): a model on a target of large "
                     "values without scaling (torch nets need the target step Scaler), or a transform not inverted")
    if bases[best_base] > 0 and score > 2 * bases[best_base]:
        found.append(f"{metric} {score:.4f} is more than twice the best simple baseline ({best_base} "
                     f"{bases[best_base]:.4f}): a broken step (a lost parameter, a transform not inverted, fallbacks)")
    ms = {k_: float(np.mean(v)) for k_, v in member_scores.items() if len(v) == n_win}
    if len(ms) > 1 and score > max(ms.values()) * (1 + 1e-6):
        found.append(f"the ensemble ({metric} {score:.4f}) is worse than every one of its members ("
                     + ", ".join(f"{k_} {v:.4f}" for k_, v in ms.items()) + "): a weighted mean cannot be; a member "
                     "inside the ensemble is not the model scored alone (a lost parameter), or a post step broke it")
    return found


anomaly = anomalies()
worst = sorted(((k_, float(np.mean(v))) for k_, v in per_series.items()), key=lambda x: -x[1])
thirds = [round(float(np.nanmean(np.concatenate([a[j * h // 3:(j + 1) * h // 3] for a in by_step]))), 4)
          for j in range(3)] if h >= 3 else None


def noise_check():
    """This run against the last accepted one (AutoHelix's $AUTOHELIX_PREVIOUS), window by window."""
    prev = Path(os.environ.get("AUTOHELIX_PREVIOUS", "/nonexistent")) / "output/valid_results.json"
    try:
        old = json.loads(prev.read_text())
    except (OSError, ValueError):
        return None
    if old.get("metric", "MASE") != metric or len(old.get("per_window", [])) != len(scores):
        return None
    d = np.asarray(scores) - np.asarray(old["per_window"])
    if wts is None:
        mean = float(d.mean())
        se = float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    else:  # weighted mean change; its standard error with the effective number of windows
        w = np.asarray(wts) / np.sum(wts)
        mean, n_eff = float(w @ d), 1.0 / float(w @ w)
        se = float(np.sqrt(w @ (d - mean) ** 2 * n_eff / (n_eff - 1) / n_eff)) if n_eff > 1 else float("nan")
    beyond = bool(np.isfinite(se) and abs(mean) > 2 * se)
    verdict = ("better than the last accepted run, beyond noise" if beyond and mean < 0 else
               "worse than the last accepted run, beyond noise" if beyond else
               "within noise of the last accepted run: not an improvement")
    return {"previous_score": old.get("valid_score", old.get("valid_mase")), "mean_change": round(mean, 6),
            "noise_2se": round(2 * se, 6), "verdict": verdict}


noise = None if inner else noise_check()


def forecast_hash():
    """One fingerprint of every window's forecast (rounded): equal fingerprints = the same forecasts."""
    import hashlib
    h_ = hashlib.sha1()
    for w in sorted(out.iterdir()):
        fc_ = pd.read_csv(w / "forecast.csv").sort_values([idc, tsc])
        h_.update(fc_.round(6).to_csv(index=False).encode())
    return h_.hexdigest()




def forecast_move(new):
    """How far this run's forecasts moved from the last accepted run's ($AUTOHELIX_PREVIOUS/output/pool.csv), in MASE
    units: per window, series and target the mean |new - old| over the horizon divided by the series' MASE scale (its
    seasonal differences before the cut), averaged. Scale-free (thousands of sales or cents alike) and comparable with a
    score. A zero scale falls back to |old|'s mean. None when there is no previous pool (the first run)."""
    try:
        old = pd.read_csv(Path(os.environ["AUTOHELIX_PREVIOUS"]) / "output/pool.csv")
    except (KeyError, OSError, ValueError):
        return None
    key = ["window", "id", "timestamp", "target"]
    new, old = new.astype({"id": str, "timestamp": str}), old.astype({"id": str, "timestamp": str})
    m = new[key + ["forecast"]].merge(old[key + ["forecast"]], on=key, how="outer", suffixes=("", "_old"))
    if m[["forecast", "forecast_old"]].isna().any().any():  # other rows or windows: a different forecast
        return float("inf")
    moves = []
    for (w, i, t), g in m.groupby(["window", "id", "target"], sort=False):
        d = float(np.mean(np.abs(g.forecast.to_numpy(float) - g.forecast_old.to_numpy(float))))
        sc = scales.get((w, i, t), float("nan"))
        if not (np.isfinite(sc) and sc > 0):
            sc = float(np.mean(np.abs(g.forecast_old.to_numpy(float)))) or 1.0
        moves.append(d / sc)
    return float(np.mean(moves)) if moves else 0.0


def forecast_changed(move):
    """1 unless this run's forecasts are the last accepted run's within MOVE_MIN (run-to-run noise of a model is
    ~1e-6 here, a real step 1e-2 and up): a step that changes no forecast is not a step, whatever its recipe diff (the
    gate `forecast_changed regress 0%` rejects it). Measured in the metric's own scale, not digits: digits depend on the
    data's units (favorita 2026-12-11: a re-run with no change differed in the 4th decimal and passed a 6-decimal hash)."""
    return 1 if move is None or move > MOVE_MIN else 0


fp = None if inner else forecast_hash()
pool_df = None if inner else pd.concat(pool, ignore_index=True)
inner or pool_df.to_csv("output/pool.csv", index=False)
move = None if inner else forecast_move(pool_df)
inner or Path("output/valid_results.json").write_text(json.dumps(
    {"metric": metric, "valid_score": round(score, 6), "seasonal_naive_score": round(wmean(naive_scores), 6),
     "skill_vs_seasonal_naive": skill(wmean(naive_scores)), "windows": n_win,
     "window_plan": {"scheme": wplan["scheme"], "asked": wplan["asked"], "got": n_win, "short": wplan["short"],
                     "cuts": [str(c) for c in cuts], "weights": None if wts is None else [round(x, 6) for x in wts]},
     "simple_baselines": bases, "best_simple_baseline": best_base,
     "skill_vs_best_simple_baseline": skill(bases[best_base]),
     "noise_check": noise,
     "per_window": [round(x, 6) for x in scores], "per_window_seasonal_naive": [round(x, 6) for x in naive_scores],
     "spread_over_windows": round(float(np.std(scores)), 6),
     "bias": round(signed[0] / signed[1], 4) if signed[1] else None,  # mean (forecast - actual) / mean |actual|
     "error_by_horizon_third": thirds,
     "horizon_groups": {f"{a}-{b}": round(wmean(v), 6) for (a, b), v in group_scores.items()},
     "extra_metrics": {x: round(float(np.nanmean(v)) if wts is None else wmean(v), 6) if np.isfinite(v).any() else None
                       for x, v in extra_scores.items()},
     "worst_series": {k_: round(v, 4) for k_, v in worst[:20]},
     "fallback_forecasts_per_window": fb_forecasts,
     "fallback_share": round(sum(fb_forecasts.values()) / n_forecasts, 4) if n_forecasts else 0.0,
     "series_without_complete_future_per_window": incomplete,
     "series_scored_with_fallback_error": {"count": len(unscored), "mean_error": round(float(np.mean(fb_errs)), 4)
                                           if fb_errs else None, "series": dict(list(unscored.items())[:20])},
     "known_as_of_columns": as_of, "known_forecast_source": fsrc, "vintages": vint is not None, "forecast_hash": fp, "forecast_move": None if move is None else round(move, 6),
     "forecast_changed": forecast_changed(move),
     "member_scores": {k_: round(float(np.mean(v)), 6) for k_, v in member_scores.items()},
     "anomalies": anomaly, "forecast_seconds": round(t_total, 1),
     "forecast_seconds_clock": round(t_clock, 1)}, indent=2) + "\n")
print(f"{n_win} {'inner' if inner else 'validation'} windows, {metric} {score:.4f} (spread {np.std(scores):.4f}), forecast.py time {t_total:.0f}s"
      + (f" summed over windows ({t_clock:.0f}s by the clock, {workers} at once)" if workers > 1 else "")
      + (f"; bias {signed[0] / signed[1]:+.1%} (forecast minus actual, of the actual level)" if signed[1] else ""))
print(f"simple baselines: " + ", ".join(f"{b} {v:.4f}" for b, v in bases.items())
      + f"; best {best_base}, skill against it " + (f"{skill(bases[best_base]):+.1%}" if skill(bases[best_base]) is not None else "n/a"))
if groups or extras:
    print(", ".join([f"{metric} steps {a}-{b}: {np.mean(v):.4f}" for (a, b), v in group_scores.items()]
                    + [f"{x} {np.nanmean(v):.4f}" for x, v in extra_scores.items()]))
if noise:
    print(f"noise check: {noise['verdict']} (change {noise['mean_change']:+.4f}, noise +-{noise['noise_2se']:.4f})")
tot = sum(v for _, v in worst) or 1.0
print("error analysis: worst series " + ", ".join(f"{k_} {v:.3f}" for k_, v in worst[:3])
      + f" ({sum(v for _, v in worst[:3]) / tot:.0%} of the summed error); by horizon third {thirds}; "
      f"worst window w{n_win - int(np.argmax(scores))} {max(scores):.4f}")
if as_of:
    print(f"known columns {as_of} are estimates (as_of): each window got " + (
        "their latest issue at its cut (data/vintages.csv), else their value at the cut held flat" if vint is not None
        else "their value at its cut, held flat, not their actual future (no data/vintages.csv)"))
if fcols:
    say = {"naive": "their seasonal-naive forecast from its cut (the lower bound of a real forecast)",
           "archive": "the latest of their past forecasts issued by its cut (data/vintages.csv), else seasonal-naive",
           "actual": "their actual future (the upper bound; a real forecast is never this good)"}
    print("known columns that are someone's forecast at forecast time (forecast): each window got "
          + "; ".join(f"{c}: {say[s_]}" for c, s_ in fsrc.items()))
if unscored:
    print(f"{len(unscored)} series scored with the fallback error ({metric} undefined for them): valid_results.json")
if inner:  # the agent's own check: no marker, no valid_results.json
    for a_ in anomaly:
        print(f"ANOMALY: {a_}")
    sys.exit(0)
if not forecast_changed(move):
    print(f"forecast unchanged: every window's forecast is the last accepted run's (moved {move:.6f} in MASE units, "
          f"under {MOVE_MIN}: re-run noise), so this step changes nothing")
print(f"##autohelix[valid_score={score:.6f}]")
# every metric config.yaml.tmpl observes must be printed, the baseline included, or the run stops at setup
print(f"##autohelix[forecast_changed={forecast_changed(move)}]")
for a_ in anomaly:  # last, so they end the output tail AutoHelix shows the next agent
    print(f"ANOMALY: {a_}")
if anomaly and os.environ.get("AUTOHELIX_ITERATION", "0") != "0":  # not the zero run, not a run's baseline
    sys.exit("the step is rejected: its score is not a fair measure of the recipe until the ANOMALY above is fixed")
