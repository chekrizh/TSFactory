"""The simple baselines validate.py scores every result against, on one series' history; also the champion's own
forecast when no result beats them (tsf report: champion/forecast.py from kit/baseline_forecast.py)."""
import numpy as np
import pandas as pd

BASELINES = ("last_value", "seasonal_naive", "drift", "mean", "moving_average", "zero")
# zero: 0 at every step. On intermittent series (mostly zero sales) it is what MAE-based metrics (MASE, MAE, WAPE)
# reward, since their optimum is the median, often 0 there: as a bar it keeps a near-zero forecast from passing as a
# result (m5, 3000 series: zeros beat every model on MASE, last on RMSSE).


def seasonal_naive(past, fut, c, idc, s):
    """fut's values of column c, its seasonal-naive forecast: the last season (s values) before the cut repeated
    forward, gaps in it filled from the value before; a series with less history repeats what it has."""
    tails = {i: x.ffill().to_numpy()[-s:] for i, x in past.groupby(idc)[c]}
    pos = fut.groupby(idc).cumcount().to_numpy()
    return pd.Series([tails[i][p % len(tails[i])] if len(tails.get(i, [])) else np.nan
                      for i, p in zip(fut[idc], pos)], index=fut.index)


def simple_forecasts(y, h, s):
    """The simple baselines on one series' history (gaps carried forward). The moving average is the mean of the last
    season (s steps), which evens out the seasonal pattern; with no season (s = 1), of the last horizon (h steps)."""
    y = pd.Series(y).ffill().bfill().to_numpy(float)
    k = min(s, len(y))
    slope = (y[-1] - y[0]) / (len(y) - 1) if len(y) > 1 else 0.0
    return {"last_value": np.repeat(y[-1], h), "seasonal_naive": y[len(y) - k + np.arange(h) % k],
            "drift": y[-1] + slope * np.arange(1, h + 1), "mean": np.repeat(np.nanmean(y), h),
            "moving_average": np.repeat(np.mean(y[-(s if s > 1 else h):]), h), "zero": np.zeros(h)}
