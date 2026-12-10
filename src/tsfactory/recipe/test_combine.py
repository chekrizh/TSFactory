"""stages/combine.py on a synthetic member store: each combining method does what its card says."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from stages import combine

H, NW = 4, 8


def store(offsets, noise, n_series=3, seed=0):
    """Members = actual + offset (per step, (h,)) + noise * N(0, 1); baselines = actual + 1."""
    rng = np.random.default_rng(seed)
    recs = [[] for _ in offsets]
    for w in range(NW):
        for i in range(n_series):
            a = rng.normal(10, 3, H)
            ts = pd.date_range(np.datetime64("2024-01-01") + np.timedelta64(7 * w, "D"), periods=H, freq="D")
            for m, (o, z) in enumerate(zip(offsets, noise)):
                recs[m].append({"key": (str(i), "y"), "w": w, "a": a, "f": a + np.asarray(o, float) +
                                z * rng.normal(size=H), "b": np.stack([a + 1.0] * 4), "ts": ts.to_numpy(), "scale": 1.0})
    return combine.build(recs)


def fit(ens, S, M):
    return combine.Combiner({"models": [{}] * M, **ens}, S, M, np.abs, H)


P = np.array([[1.0] * H, [2.0] * H, [3.0] * H, [10.0] * H])


def test_weighted_methods_favour_the_good_member():
    S = store([0, 0, 0, 0], [0.1, 1.0, 1.0, 5.0])
    for c in ("inverse_error", "best", "caruana", "stacking", "ewa"):
        cb = fit({"combine": c, "beat_median": False}, S, 4)
        kind, w, _ = cb.top
        assert kind == "w" and np.argmax(w) == 0 and np.isclose(w.sum(), 1), (c, w)
    w = fit({"combine": "inverse_error", "shrink": 0.0, "beat_median": False}, S, 4).top[1]
    assert np.allclose(w, 0.25)  # shrunk all the way: equal weights
    w = fit({"combine": "subset", "k": 2, "beat_median": False}, S, 4).top[1]
    assert np.isfinite(w).all() and np.argmax(w) == 0


def test_too_few_windows_give_equal_weights():
    S = store([0, 0], [0.1, 3.0])
    S = combine.sub(S, S["W"] < 2)  # 2 windows
    assert np.allclose(fit({"combine": "best"}, S, 2).top[1], 0.5)


def test_a_fitted_combiner_that_loses_to_the_median_is_replaced():
    S = store([0, 3, -1], [0.1, 0.1, 0.1])  # the median is the unbiased member; equal weights are 2/3 too high
    assert fit({"combine": "inverse_error", "shrink": 0.0}, S, 3).top[0] == "median"


def test_point_combiners():
    assert fit({}, None, 4).point(P, None, 1.0).tolist() == [4.0] * H
    assert fit({"combine": "median"}, None, 4).point(P, None, 1.0).tolist() == [2.5] * H
    assert fit({"combine": "trimmed", "trim": 0.25}, None, 4).point(P, None, 1.0).tolist() == [2.5] * H
    assert fit({"combine": "trimmed", "trim": 0.25, "winsorize": True}, None, 4).point(P, None, 1.0).tolist() == \
        [2.5] * H


def test_select_screen_and_islands():
    S = store([0, 0, 0, 0], [0.1, 0.2, 0.3, 8.0])
    assert fit({"select": ["screen"], "combine": "mean"}, S, 4).idx == [0, 1, 2]  # 3: worse than baseline (a + 1)
    S6 = store([0] * 6, [0.1, 0.12, 0.14, 0.16, 0.18, 8.0])  # islands needs a few members to see a jump
    assert fit({"select": ["islands"], "combine": "mean"}, S6, 6).idx == [0, 1, 2, 3, 4]
    assert fit({"select": [{"screen": {"max_members": 2}}]}, S, 4).idx == [0, 1]


def test_by_horizon_and_by_calendar():
    S = store([[0, 0, 3, 3], [3, 3, 0, 0]], [0.05, 0.05])
    cb = fit({"by_horizon": [{"steps": [1, 2], "combine": "best"}, {"steps": [3, 4], "combine": "best"}]}, S, 2)
    assert cb.point(P[:2], None, 1.0).tolist() == [1.0, 1.0, 2.0, 2.0]
    # steps 1-2 fall on Mon-Tue, 3-4 on Wed-Thu: the same split by weekday
    cb = fit({"by_calendar": {"by": "dayofweek", "bags": [[0, 1], [2, 3, 4, 5, 6]], "combine": "best"}}, S, 2)
    ts = pd.date_range("2025-01-06", periods=H, freq="D").to_numpy()  # a Monday
    assert cb.point(P[:2], ts, 1.0).tolist() == [1.0, 1.0, 2.0, 2.0]


def test_bias_correction():
    S = store([2, 2], [0.1, 0.1])  # both members 2 too high: the combination too
    cb = fit({"bias_correction": True}, S, 2)
    assert len(cb.bias) == 1 and abs(cb.bias[0][2] + 2) < 0.5  # a near -2 (b near 1)
    S = store([0, 0], [0.5, 0.5])  # no bias: no gain walk-forward, not applied (or a negligible line)
    assert all(abs(k0) < 0.5 for *_, k0, _k1 in fit({"bias_correction": True}, S, 2).bias)


def test_hedge_runs_and_weights_candidates():
    S = store([0, 0, 0], [0.1, 1.0, 2.0])
    cb = fit({"combine": "hedge", "beat_median": False}, S, 3)
    v = cb.top[1][0]
    assert cb.top[0] == "hedge" and np.isclose(v.sum(), 1) and v[1] > v[0]  # stacking beats the mean here


def test_quantile_combinations():
    rng = np.random.default_rng(0)
    smp = [rng.normal(0, s, (H, 400)) for s in (1.0, 2.0, 3.0)]
    qs = [0.1, 0.5, 0.9]
    width = lambda d: float(np.mean(d[0.9] - d[0.1]))
    ext = combine.quantiles({"quantiles": {"trimmed": {"trim": 1, "side": "exterior"}}}, smp, np.zeros(H), qs, [0, 1, 2])
    inn = combine.quantiles({"quantiles": {"trimmed": {"trim": 1, "side": "interior"}}}, smp, np.zeros(H), qs, [0, 1, 2])
    assert width(ext) < width(inn)
    for how in ("median", "mean", "pool_adjusted", "pool"):
        d = combine.quantiles({"quantiles": how}, smp, np.zeros(H), qs, [0, 1, 2])
        assert (d[0.1] <= d[0.5]).all() and (d[0.5] <= d[0.9]).all(), how
    d = combine.quantiles({"quantiles": "mean"}, smp, np.zeros(H), qs, [0, 1, 2])
    assert 1.9 < width(d) / 2.563 < 2.1  # Vincentization: the mean member width (sd 2)


def test_trimmed_and_quantiles_never_empty():
    two = P[:2]
    assert np.isfinite(fit({"combine": "trimmed", "trim": 0.5}, None, 2).point(two, None, 1.0)).all()
    assert fit({"combine": "trimmed", "trim": 0.5, "winsorize": True}, None, 2).point(two, None, 1.0).tolist() == \
        [1.5] * H
    rng = np.random.default_rng(0)
    for m in (1, 2):
        smp = [rng.normal(0, 1, (H, 50)) for _ in range(m)]
        d = combine.quantiles({"quantiles": {"trimmed": {"trim": 1}}}, smp, np.zeros(H), [0.1, 0.5, 0.9], list(range(m)))
        assert all(np.isfinite(v).all() for v in d.values())


def test_quantiles_follow_the_final_point():
    rng = np.random.default_rng(0)
    smp = [rng.normal(0, 1, (H, 200)), rng.normal(0, 2, (H, 200))]
    point = np.full(H, 5.0)  # e.g. moved by a post step
    for how in ("pool", "median", "mean", "pool_adjusted", {"trimmed": {"trim": 0}}):
        d = combine.quantiles({"quantiles": how}, smp, point, [0.1, 0.5, 0.9], [0, 1])
        assert np.allclose(d[0.5], 5.0, atol=0.2), how


def test_bias_is_fitted_on_the_combination_point_makes():
    S = store([2, 0], [0.05, 0.05])  # member 0 is 2 too high
    cb = fit({"by_horizon": [{"steps": [1, H], "combine": "best"}], "bias_correction": True}, S, 2)
    assert np.allclose(cb.point(P[:2], None, 1.0), 2.0, atol=0.2)  # best = member 1, unbiased: nothing to correct


def test_hedge_in_a_calendar_bag_absent_from_some_windows():
    S = store([0, 0], [0.1, 1.0])
    cb = fit({"by_calendar": {"by": "dayofweek", "bags": [[6]], "combine": "hedge"}}, S, 2)
    ts = pd.date_range("2025-01-09", periods=H, freq="D").to_numpy()  # Thursday..Sunday
    assert np.isfinite(cb.point(P[:2], ts, 1.0)).all()


def test_overlapping_windows_are_not_learned_from():
    S = store([0, 0], [0.1, 1.0])
    assert fit({"step": 1}, S, 2).gap == H and fit({}, S, 2).gap == 1
