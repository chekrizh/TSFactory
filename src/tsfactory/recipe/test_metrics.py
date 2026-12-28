"""Quantile metrics in metrics.series_error (dev test, not copied to tasks). The SQL reference value was computed with
fev's own SQL (fev/metrics.py, SQL._per_quantile_level) on the same arrays."""
import numpy as np

from metrics import METRICS, QUANTILE_METRICS, series_error

PAST = [1, 2, 4, 2, 3, 5, 2, np.nan, 6]  # season 3, one missing value: the seasonal error skips it, as fev does
ACTUAL = [3, 1, 7, 4]
QS = {0.1: [2, 0, 4, 5], 0.5: [3, 1, 6, 5], 0.9: [4, 3, 8, 5]}


def test_sql_matches_fev():
    assert abs(series_error("SQL", ACTUAL, QS[0.5], PAST, 3, QS) - 0.6041666666666666) < 1e-12


def test_sql_is_a_quantile_metric():
    assert "SQL" in METRICS and set(QUANTILE_METRICS) == {"WQL", "SQL"}


def test_sql_undefined_without_seasonal_error():
    assert np.isnan(series_error("SQL", ACTUAL, QS[0.5], np.ones(6), 3, QS))  # constant past: no scale, like MASE


def test_sql_point_quantiles_equal_mase():  # every quantile at the point forecast: SQL is MASE
    pt = QS[0.5]
    assert abs(series_error("SQL", ACTUAL, pt, PAST, 3, {q: pt for q in (0.1, 0.5, 0.9)})
               - series_error("MASE", ACTUAL, pt, PAST, 3)) < 1e-12
