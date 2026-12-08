"""Forecast error of one series (lower is better), shared by validate.py and forecast.py.

The metric comes from data/task.json `metric` (default MASE). MASE scales the mean absolute error by the series'
in-sample seasonal-naive error; when that scale is undefined (history shorter than a season, constant history) the
series is scored with `fallback_error` instead and reported separately, never dropped silently.
Arrays: actual/pred (h,) or (h, components); hist (n,) or (n, components). Multi-component errors are averaged.
"""
import warnings

import numpy as np

METRICS = ("MASE", "RMSSE", "MAE", "RMSE", "WAPE", "MAPE", "sMAPE", "WQL")
# MAPE: percent of the actual; points whose actual is 0 are left out (a series of zeros goes to the fallback error); it rewards
# forecasting low (its optimum is below the median), so a gate on it pulls forecasts down: use it when the user asks.
# sMAPE: as in M3/M4, 0-200 %. RMSSE: M5's scaled RMSE, for when large misses cost more than their size.
# WQL: weighted quantile loss over the passport's quantile_levels (the forecast's `T|q` columns), as in fev/AutoGluon.


def series_error(metric, actual, pred, hist, s, quantiles=None):
    """Error of one series, or nan when the metric is undefined for it. quantiles: {q: predicted values} for WQL."""
    actual = np.asarray(actual, float)
    e = np.abs(actual - np.asarray(pred, float))
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an all-NaN mean is the "undefined" answer, not a problem
        if metric in ("MASE", "RMSSE"):
            hist = np.asarray(hist, float)
            d = hist[s:] - hist[:-s] if len(hist) > s else np.full((1,) + hist.shape[1:], np.nan)
            if metric == "MASE":
                scale = np.nanmean(np.abs(d), axis=0)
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
            if not quantiles:
                raise SystemExit("WQL needs quantile forecasts: set quantile_levels in task.json")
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
        else:
            raise SystemExit(f"task.json: unknown metric {metric!r}, known: {', '.join(METRICS)}")
    v = np.atleast_1d(v)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def fallback_error(actual, pred, hist):
    """Mean absolute error relative to the mean level of the history (plain MAE when that level is 0)."""
    e = float(np.nanmean(np.abs(np.asarray(actual, float) - np.asarray(pred, float))))
    lvl = float(np.nanmean(np.abs(np.asarray(hist, float)))) if np.size(hist) else 0.0
    return e / lvl if np.isfinite(lvl) and lvl > 0 else e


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
    print("metrics ok")
