import numpy as np

from baselines import BASELINES, simple_forecasts


def test_every_baseline_forecasts_h_steps_and_zero_is_zero():
    f = simple_forecasts(np.array([0, 0, 3, 0, 0, 0, 3, 0, 0, 3.0]), 4, 7)
    assert set(f) == set(BASELINES) and all(len(v) == 4 for v in f.values())
    assert (f["zero"] == 0).all()
    # on this intermittent series zero beats the mean under MAE (median 0), not under squared error
    y = np.array([0, 0, 3, 0.0])
    assert np.abs(y - f["zero"]).mean() < np.abs(y - f["mean"]).mean()
    assert ((y - f["zero"]) ** 2).mean() > ((y - f["mean"]) ** 2).mean()
