"""Where the validation windows lie: the one place that chooses them (the checks after each iteration, the zero run,
the champion, the pool; and, separately, the windows the agent scores its own tries on).

A window is a cut (the last timestamp of its past) and the horizon after it; validate.py refits the recipe on the
past and scores the forecast of the next `horizon` steps. A task sets them in the `validation` section of its
settings.yaml (kit/ itself is not edited; an own rule goes in a file of the task folder, scheme `function`):

validation:
  checks:              # the checks after each iteration, the zero run, the champion, the pool's weights
    scheme: last       # last: the last windows, one after another
                       # spread_year: spread evenly over the last year, the latest always in; when the year holds
                       #   fewer windows than asked, the last ones
                       # all: every window the history allows
                       # function: your own, `function: <file in the task folder>` defining
                       #   windows(end, horizon, freq, lengths, settings) -> [cut, ...] or [(cut, weight), ...]
    windows: 13        # how many; auto: AutoGluon's rule (5 for fewer than 20 series, 3 for fewer than 100, else 2)
    step: null         # data steps between two windows' cuts; null: the horizon (less: windows overlap)
    weights: equal     # equal, or decay: a window `half_life` windows older weighs half as much
    half_life: null
    exclude: []        # [[from, to], ...]: no window whose forecast days touch these dates (both ends included)
  agent:               # the windows the agent scores its tries on (the `score` tool, validate.py --inner)
    scheme: last       # the same schemes, or before_checks: as many as the checks, right before the first of them
    windows: auto
    ...

Why these defaults (validation-review 20/21, 2026-12-15, 12 fev tasks, hourly to quarterly): the last 13 windows
ordered models as their future did more often than AutoGluon's 5/3/2 (rank correlation 0.83 against 0.79 for a
model used for many horizons; next horizon: the picked model lost 10.1% against 12.1% to the best). The agent keeps
AutoGluon's few windows for its tries: they cost the same as before, and the checks on 13 windows judge its step.

History: a series of median length keeps max(2h+1, 10) points before the first window (as AutoGluon). When fewer
windows fit than asked, the plan says so (`short`); validate.py, `tsf status` and the passport check print it. The
passport's validation.cutoffs (dates fixed by the request) replace the checks' windows.

Not yet supported, refused when set: window_length (other than the horizon), data_delay, held_back, fit_once.

Usage: python kit/validation_windows.py   (from the task folder): prints both window sets."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.frequencies import to_offset
from settings import VALIDATION as DEFAULT  # kit/ is on the path: validate.py and the others run from it

SCHEMES = ("last", "spread_year", "all", "function")
NOT_YET = ("window_length", "data_delay", "held_back", "fit_once")


def autogluon_count(n_series: int) -> int:
    """AutoGluon's window count (TimeSeriesPredictor._recommend_num_val_windows_auto, best_quality preset; read in
    autogluon master fa30f56, 2026-12). AutoGluon gives no reason for these numbers."""
    return 5 if n_series < 20 else 3 if n_series < 100 else 2


def max_windows(lengths, h: int, st: int) -> int:
    """How many windows `st` apart fit while a series of median length keeps max(2h+1, 10) points before the first
    one (at least one window, as AutoGluon)."""
    if not len(lengths):
        return 1
    return max(1, int((np.median(lengths) - max(2 * h + 1, 10) - h) // st + 1))


def settings(task: Path = Path(".")) -> dict:
    """The task's `validation` section of settings.yaml over DEFAULT (each set's keys merged one by one)."""
    import yaml
    out = {k: {**v, "exclude": list(v["exclude"])} for k, v in DEFAULT.items()}
    f = task / "settings.yaml"
    own = ((yaml.safe_load(f.read_text()) or {}).get("validation") or {}) if f.exists() else {}
    for k, v in own.items():
        if k not in out or not isinstance(v, dict):
            raise ValueError(f"settings.yaml validation: unknown entry {k!r} (checks, agent)")
        out[k].update(v)
    return out


def check(cfg: dict, name: str):
    """A refusal for settings this file cannot honour, else None."""
    if bad := [k for k in NOT_YET if cfg.get(k) not in (None, 0, False)]:
        return f"validation.{name}: {', '.join(bad)} not supported yet (validation_windows.py)"
    allowed = SCHEMES + (("before_checks",) if name == "agent" else ())
    if cfg["scheme"] not in allowed:
        return f"validation.{name}.scheme {cfg['scheme']!r}: one of {', '.join(allowed)}"
    n = cfg["windows"]
    if n != "auto" and not (isinstance(n, int) and n >= 1):
        return f"validation.{name}.windows {n!r}: a whole number from 1, or auto"
    if cfg.get("step") is not None and not (isinstance(cfg["step"], int) and cfg["step"] >= 1):
        return f"validation.{name}.step {cfg['step']!r}: a whole number of data steps from 1, or null"
    if cfg["weights"] not in ("equal", "decay") or (cfg["weights"] == "decay" and not (cfg.get("half_life") or 0) > 0):
        return f"validation.{name}.weights: equal, or decay with half_life > 0"
    if cfg["scheme"] == "function" and not cfg.get("function"):
        return f"validation.{name}: scheme function needs `function: <file in the task folder>`"
    return None


def touches(cut, h, step, exclude) -> bool:
    """Does the window after `cut` forecast a day inside one of the excluded [from, to] periods?"""
    first, last = cut + step, cut + h * step
    return any(first <= pd.Timestamp(b) and pd.Timestamp(a) <= last for a, b in exclude or [])


def bad_own(got, lengths, h, end, step, cfg):
    """Why an own function's windows [(cut, weight), ...] cannot be used (the limits the built-in schemes keep), or
    None: no windows, a repeated cut, a negative or all-zero weight, a window past history_end or touching an excluded
    period, a series of median length with fewer than max(2h+1, 10) points before the first cut."""
    if not got:
        return "none"
    c = [x for x, _ in got]
    if len(set(c)) < len(c):
        return f"a cut repeated ({sorted({str(x.date()) for x in c if c.count(x) > 1})})"
    if any(w < 0 for _, w in got) or not sum(w for _, w in got) > 0:
        return "weights must be 0 or more, not all 0"
    if late := [x for x in c if x + h * step > end]:
        return f"the window after {late[0].date()} ends after history_end {end.date()}"
    if hit := [x for x in c if touches(x, h, step, cfg.get("exclude"))]:
        return f"the window after {hit[0].date()} touches an excluded period"
    need, after = max(2 * h + 1, 10), len(pd.date_range(c[0], end, freq=step)) - 1
    if len(lengths) and np.median(lengths) - after < need:
        return (f"a series of median length ({int(np.median(lengths))} points) keeps fewer than {need} points before "
                f"the first cut {c[0].date()}")
    return None


def cuts(lengths, h: int, end, step, cfg: dict, task: Path = Path("."), name: str = "checks") -> dict:
    """The windows of one set: {cuts (oldest first), weights (None: equal), asked, got, short (why fewer than asked, or
    None), scheme}. lengths: observed target points per series; step: the data frequency (an offset)."""
    if err := check(cfg, name):
        raise ValueError(err)
    end = pd.Timestamp(end)
    st = int(cfg.get("step") or h)
    asked = autogluon_count(len(lengths)) if cfg["windows"] == "auto" else int(cfg["windows"])
    kmax = max_windows(lengths, h, st)
    back = [end - (h + (k - 1) * st) * step for k in range(1, kmax + 1)]  # newest first
    allowed = [c for c in back if not touches(c, h, step, cfg.get("exclude"))]
    short = None
    if cfg["scheme"] == "function":
        spec = importlib.util.spec_from_file_location("own_windows", task / cfg["function"])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        got = [x if isinstance(x, (tuple, list)) else (x, 1.0) for x in mod.windows(end, h, step, lengths, cfg)]
        got = sorted((pd.Timestamp(c), float(w)) for c, w in got)
        if err := bad_own(got, lengths, h, end, step, cfg):
            raise ValueError(f"validation.{name}: the windows of {cfg['function']}: {err}")
        out_c, out_w = [c for c, _ in got], [w for _, w in got]
        return {"cuts": out_c, "weights": None if len(set(out_w)) <= 1 else list(np.asarray(out_w) / sum(out_w)),
                "asked": len(out_c), "got": len(out_c), "short": None, "scheme": "function"}
    if cfg["scheme"] == "all":
        pick = allowed
        asked = len(pick)
    elif cfg["scheme"] == "spread_year":
        year = len(pd.date_range(end - pd.DateOffset(years=1), end, freq=step)) - 1  # data steps in a year
        in_year = [c for c in allowed if end - c <= year * step]  # cut within the year: the window's days are too
        if len(in_year) > asked:
            pick = [in_year[i] for i in sorted(set(np.round(np.linspace(0, len(in_year) - 1, asked)).astype(int)))]
        else:
            pick = allowed[:asked]
    else:  # last
        pick = allowed[:asked]
    if len(pick) < asked:
        short = (f"asked {asked} windows, the history holds {len(pick)}: a series of median length "
                 f"({int(np.median(lengths)) if len(lengths) else 0} points) keeps {max(2 * h + 1, 10)} points before "
                 "the first window" + (" and the excluded periods drop others" if len(allowed) < len(back) else ""))
    weights = None
    if cfg["weights"] == "decay" and len(pick) > 1:
        w = 0.5 ** (np.arange(len(pick)) / float(cfg["half_life"]))  # newest first
        weights = list((w / w.sum())[::-1])
    return {"cuts": pick[::-1], "weights": weights, "asked": asked, "got": len(pick), "short": short,
            "scheme": cfg["scheme"]}


def plan(task: Path = Path("."), which: str = "checks", meta=None, hist=None) -> dict:
    """The windows of `which` (checks or agent) for the task in `task` (its data/ and settings.yaml)."""
    meta = meta or json.loads((task / "data/task.json").read_text())
    idc, targets = meta["id_column"], meta["target_columns"]
    if hist is None:
        hist = pd.read_csv(task / "data/history.csv", parse_dates=[meta["timestamp_column"]])
    lengths = hist.groupby(idc)[targets].count().max(axis=1).to_numpy()
    h, step, end = int(meta["horizon"]), to_offset(meta["freq"]), pd.Timestamp(meta["history_end"])
    sets = settings(task)
    fixed = (meta.get("validation") or {}).get("cutoffs")  # the request fixed the dates
    if fixed:
        chk = {"cuts": sorted(pd.Timestamp(c) for c in fixed), "weights": None, "asked": len(fixed), "got": len(fixed),
               "short": None, "scheme": "passport (validation.cutoffs)"}
    else:
        chk = cuts(lengths, h, end, step, sets["checks"], task, "checks")
    if which == "checks":
        return chk
    cfg = sets["agent"]
    if err := check(cfg, "agent"):
        raise ValueError(err)
    if cfg["scheme"] != "before_checks":
        return cuts(lengths, h, end, step, cfg, task, "agent")
    # before_checks: as many as the checks, same spacing, shifted back so the last ends at the first check's cut
    c = chk["cuts"]
    back = len(pd.date_range(c[0], c[-1], freq=step)) - 1 + h
    return {**chk, "cuts": [x - back * step for x in c], "scheme": "before_checks", "short": None}


def describe(p: dict, h: int, step) -> str:
    """One line: how many windows, the forecast days they cover, and a shortfall."""
    c = p["cuts"]
    return (f"{p['got']} windows ({p['scheme']}{', weighted toward recent' if p['weights'] else ''}), forecasting "
            f"{(c[0] + step).date()} .. {(c[-1] + h * step).date()}" + (f"; {p['short']}" if p["short"] else ""))


if __name__ == "__main__":
    m = json.loads(Path("data/task.json").read_text())
    for w in ("checks", "agent"):
        try:
            print(f"{w}: {describe(plan(which=w, meta=m), int(m['horizon']), to_offset(m['freq']))}")
        except ValueError as e:
            sys.exit(str(e))
