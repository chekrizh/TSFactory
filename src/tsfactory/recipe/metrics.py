"""Forecast error of one series (lower is better), shared by validate.py and forecast.py.

The metric comes from data/task.json `metric` (default MASE). MASE scales the mean absolute error by the series'
in-sample seasonal-naive error; when that scale is undefined (history shorter than a season, constant history) the
series is scored with `fallback_error` instead and reported separately, never dropped silently.
Arrays: actual/pred (h,) or (h, components); hist (n,) or (n, components). Multi-component errors are averaged.
"""
import functools
import importlib.util
import warnings
from pathlib import Path

import numpy as np

METRICS = ("MASE", "RMSSE", "MAE", "RMSE", "WAPE", "MAPE", "sMAPE", "WQL", "SQL", "TheilU", "DirectionMiss")
QUANTILE_METRICS = ("WQL", "SQL")  # scored on the forecast's quantile columns `T|q` (task.json quantile_levels)
# TheilU: RMSE over the RMSE of the last value held flat (< 1: better than no change). DirectionMiss: % of steps whose
# move from the last value goes the wrong way (up vs down), for when the direction is what is used.
# A task's own metric: a function name(actual, pred, hist, s) -> float, lower is better, in data/custom_metrics.py;
# name it in `metric` or `extra_metrics` (check_passport.py finds it there).


@functools.lru_cache(None)
def custom(name, folder="data"):
    """The task's own metric `name` from <folder>/custom_metrics.py, or None."""
    p = Path(folder) / "custom_metrics.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("custom_metrics", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, name, None)
# MAPE: percent of the actual; points whose actual is 0 are left out (a series of zeros goes to the fallback error); it rewards
# forecasting low (its optimum is below the median), so a gate on it pulls forecasts down: use it when the user asks.
# sMAPE: as in M3/M4, 0-200 %. RMSSE: M5's scaled RMSE, for when large misses cost more than their size.
# WQL: weighted quantile loss over the passport's quantile_levels (the forecast's `T|q` columns), as in fev/AutoGluon.
# SQL: scaled quantile loss, fev's headline metric: the quantile loss scaled by the in-sample seasonal error, as MASE
#   scales the absolute error; with every quantile at the point forecast (symmetric levels) it equals MASE.


def series_error(metric, actual, pred, hist, s, quantiles=None):
    """Error of one series, or nan when the metric is undefined for it. quantiles: {q: predicted values} for WQL and SQL."""
    actual = np.asarray(actual, float)
    e = np.abs(actual - np.asarray(pred, float))
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an all-NaN mean is the "undefined" answer, not a problem
        if metric in QUANTILE_METRICS and not quantiles:
            raise SystemExit(f"{metric} needs quantile forecasts: set quantile_levels in task.json")
        if metric in ("MASE", "RMSSE", "SQL"):
            hist = np.asarray(hist, float)
            d = hist[s:] - hist[:-s] if len(hist) > s else np.full((1,) + hist.shape[1:], np.nan)
            if metric in ("MASE", "SQL"):
                scale = np.nanmean(np.abs(d), axis=0)
                if metric == "SQL":  # fev: 2|(y - f_q)((y <= f_q) - q)|, mean over steps and levels
                    e = sum(2 * np.abs((actual - np.asarray(f, float)) * ((actual <= np.asarray(f, float)) - q))
                            for q, f in quantiles.items()) / len(quantiles)
                v = np.nanmean(e, axis=0) / np.where(scale > 0, scale, np.nan)
            else:
                scale = np.nanmean(d ** 2, axis=0)
                v = np.sqrt(np.nanmean(e ** 2, axis=0) / np.where(scale > 0, scale, np.nan))
        elif metric == "MAPE":
            v = 100 * np.nanmean(e / np.where(actual != 0, np.abs(actual), np.nan), axis=0)
        elif metric == "sMAPE":
            den = np.abs(actual) + np.abs(np.asarray(pred, float))
            v = 200 * np.nanmean(np.where(den > 0, e / np.where(den > 0, den, 1), 0.0), axis=0)
        elif metric == "WQL":
            tot = np.nansum(np.abs(actual), axis=0)
            loss = sum(np.nansum(np.maximum(q * (actual - np.asarray(f, float)), (q - 1) * (actual - np.asarray(f, float))),
                                 axis=0) for q, f in quantiles.items())
            v = 2 * loss / len(quantiles) / np.where(tot > 0, tot, np.nan)
        elif metric == "MAE":
            v = np.nanmean(e, axis=0)
        elif metric == "RMSE":
            v = np.sqrt(np.nanmean(e ** 2, axis=0))
        elif metric == "WAPE":  # per-series WAPE averaged over series, not one pooled sum
            tot = np.nansum(np.abs(np.asarray(actual, float)), axis=0)
            v = np.nansum(e, axis=0) / np.where(tot > 0, tot, np.nan)
        elif metric in ("TheilU", "DirectionMiss"):
            hist = np.asarray(hist, float)
            last = hist[-1] if len(hist) else np.full(actual.shape[1:], np.nan)
            if metric == "TheilU":
                base = np.sqrt(np.nanmean((actual - last) ** 2, axis=0))
                v = np.sqrt(np.nanmean(e ** 2, axis=0)) / np.where(base > 0, base, np.nan)
            else:
                da, dp = np.sign(actual - last), np.sign(np.asarray(pred, float) - last)
                v = 100 * np.nanmean(np.where(da != 0, (da != dp).astype(float), np.nan), axis=0)
        elif custom(metric):
            v = custom(metric)(actual, np.asarray(pred, float), np.asarray(hist, float), s)
        else:
            raise SystemExit(f"task.json: unknown metric {metric!r}, known: {', '.join(METRICS)} or a function in "
                             "data/custom_metrics.py")
    v = np.atleast_1d(v)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


MOVE_MIN = 0.0005  # a forecast that moved less than this (in MASE units) is the same one re-run (noise ~1e-6, a step 1e-2+)


def mase_move(new, old, hist, s):
    """Mean |new - old| over the horizon in the series' MASE scale (seasonal differences of its history before the
    cut; a zero or missing scale falls back to |old|'s mean): scale-free, so units (thousands of sales, cents) don't
    matter. validate.py's step gate and pool.py's duplicate filter both measure with it."""
    d = float(np.mean(np.abs(np.asarray(new, float) - np.asarray(old, float))))
    hist = np.asarray(hist, float)
    sc = float(np.nanmean(np.abs(hist[s:] - hist[:-s]))) if len(hist) > s else float("nan")
    if not (np.isfinite(sc) and sc > 0):
        sc = float(np.mean(np.abs(np.asarray(old, float)))) or 1.0
    return d / sc


def fallback_error(actual, pred, hist):
    """Mean absolute error relative to the mean level of the history (plain MAE when that level is 0)."""
    e = float(np.nanmean(np.abs(np.asarray(actual, float) - np.asarray(pred, float))))
    lvl = float(np.nanmean(np.abs(np.asarray(hist, float)))) if np.size(hist) else 0.0
    return e / lvl if np.isfinite(lvl) and lvl > 0 else e


def wmedian(P, w):
    """Weighted median over members (axis 0 of P): per cell, the first value in sorted order whose cumulative weight
    reaches half the total (D-wabi's point_policy.center; kit/dwabi_tsf.py, forecast.py's `combine: median` blend)."""
    w = np.asarray(w, float)
    o = np.argsort(P, axis=0, kind="stable")
    stop = np.argmax(np.cumsum(w[o], axis=0) >= w.sum() / 2, axis=0)
    return np.take_along_axis(P, np.take_along_axis(o, stop[None], 0), 0)[0]


if __name__ == "__main__":
    h = np.array([1, 2, 3, 1, 2, 3], float)
    assert np.isnan(series_error("MASE", [1, 2], [1, 3], np.ones(6), 3))      # constant history: undefined
    assert np.isnan(series_error("MASE", [1, 2], [1, 3], [1.0, 2.0], 3))      # shorter than a season
    assert series_error("MASE", [1, 2], [1, 3], [1, 2, 3, 2, 3, 4], 3) == 0.5
    assert series_error("WAPE", [1, 3], [2, 3], h, 3) == 0.25
    assert abs(series_error("RMSE", [0, 0], [3, 4], h, 3) - np.sqrt(12.5)) < 1e-12
    assert fallback_error([2, 2], [1, 3], [2, 2]) == 0.5
    assert series_error("MAPE", [2, 4], [1, 5], h, 3) == 37.5
    assert np.isnan(series_error("MAPE", [0, 0], [1, 1], h, 3))                # actual 0: undefined
    assert abs(series_error("sMAPE", [1, 3], [3, 3], h, 3) - 50.0) < 1e-12
    assert series_error("RMSSE", [1, 2], [1, 2], [1, 2, 3, 2, 3, 4], 3) == 0.0
    assert abs(series_error("WQL", [2, 2], [2, 2], h, 3, {0.5: [1, 3]}) - 0.5) < 1e-12
    assert series_error("TheilU", [4, 5], [4, 5], h, 3) == 0.0 and series_error("TheilU", [4, 5], [3, 3], h, 3) == 1.0
    assert series_error("DirectionMiss", [4, 2, 3], [4, 5, 9], h, 3) == 50.0  # last 3: up right, down wrong, flat out
    print("metrics ok")


def auto_windows(lengths, h, n=None, step=None):
    """How many windows `step` apart (default h) AutoGluon's rule gives (n: a count asked for instead of 5/3/2), capped
    so that max(2h+1, 10) points stay before the first one in a series of median length: the windows of tune and
    ensemble weights inside each validation window's past (forecast.py). The validation windows themselves:
    validation_windows.py (the same rule there as max_windows and autogluon_count)."""
    n = n or (5 if len(lengths) < 20 else 3 if len(lengths) < 100 else 2)
    if not len(lengths):
        return 1
    return min(n, max(1, int((np.median(lengths) - max(2 * h + 1, 10) - h) // (step or h) + 1)))

