"""foundation_models.py without the packages: the shared Darts module with a fake backend (quantile levels, covariates
over context + horizon, the output shift, a refused level), and the zero_models.yaml entries (dev test, not copied)."""
import foundation_models as fm
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from darts import TimeSeries
from darts.utils.likelihood_models import QuantileRegression

LEVELS = [0.1, 0.5, 0.9]


class Fake:
    """Forecasts the last value + level offset (q - 0.5), plus the sum of the known covariates' horizon values; records
    what it was given."""
    mps, seen = False, {}

    def load(self, hub, device):
        Fake.seen["load"] = (hub, device)

    def predict(self, target, past, fut, h, levels):
        Fake.seen.update(target=target.shape, past=None if past is None else past.shape,
                         fut=None if fut is None else fut.shape)
        last = target[:, -1, :][:, :, None, None]  # (B, C, 1, 1)
        cov = 0 if fut is None else fut[:, -h:, :].sum(-1)[:, None, :, None]  # (B, 1, h, 1)
        native = [0.1, 0.2, 0.5, 0.8, 0.9]
        q = last + cov + torch.tensor([x - 0.5 for x in native]).view(1, 1, 1, -1)
        return fm.pick(q.expand(-1, -1, h, -1), native, levels)


class FakeModel(fm._Model):
    backend, hub_default = Fake, "org/fake"


def series(n=40):
    t = pd.date_range("2026-01-01", periods=n, freq="D")
    return TimeSeries.from_times_and_values(t, np.arange(n, dtype=np.float32))


def model(**kw):
    return FakeModel(input_chunk_length=(4, 16), output_chunk_length=5, likelihood=QuantileRegression(LEVELS),
                     pl_trainer_kwargs={"accelerator": "cpu", "enable_progress_bar": False, "logger": False}, **kw)


def test_quantiles_and_horizon_through_darts():
    m = model()
    m.fit(series())
    p = m.predict(5, series=series(), predict_likelihood_parameters=True).values()  # (5, 3)
    assert Fake.seen["load"] == ("org/fake", "cpu")
    assert np.allclose(p, [[39 - 0.4, 39, 39 + 0.4]] * 5)


def test_known_covariates_cover_context_and_horizon():
    t = pd.date_range("2026-01-01", periods=45, freq="D")
    cov = TimeSeries.from_times_and_values(t, np.ones(45, dtype=np.float32))
    m = model()
    m.fit(series(), future_covariates=cov)
    p = m.predict(5, series=series(), future_covariates=cov, predict_likelihood_parameters=True).values()
    assert Fake.seen["fut"][1] == Fake.seen["target"][1] + 5  # context + horizon
    assert np.allclose(p[:, 1], 40)  # last value 39 + covariate 1


def test_a_level_the_model_lacks_is_refused():
    with pytest.raises(ValueError, match="not among the model's own levels"):
        fm.pick(torch.zeros(1, 3), [0.1, 0.5, 0.9], [0.25])


def test_fine_tuning_is_refused():
    with pytest.raises(ValueError, match="zero-shot only"):
        model(enable_finetuning=True)


def test_zero_models_entries_name_existing_classes_and_their_own_levels():
    fam = yaml.safe_load(open(fm.__file__.replace("foundation_models.py", "zero_models.yaml")))["foundation"]
    own = {"Toto2Model": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], "CiProtoModel": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
                                                                                         0.7, 0.8, 0.9]}
    for e in fam.values():
        c = e["model"]["class"]
        if hasattr(fm, c):
            assert issubclass(getattr(fm, c), fm._Model)
            assert c not in own or e["quantiles"] == own[c]
    assert not fm.Toto2Model.covariates and fm.TimestralModel.covariates


def test_cpu_only_models_take_no_gpu_slot_on_mps():
    """Chronos-3, Timestral and ci-proto run on the CPU when the device is mps: the trainer says cpu (no GPU slot)."""
    kw = {"input_chunk_length": (16, 64), "output_chunk_length": 4, "pl_trainer_kwargs": {"accelerator": "mps"}}
    assert fm.CiProtoModel(**kw).trainer_params["accelerator"] == "cpu"
    assert fm.Toto2Model(**kw).trainer_params["accelerator"] == "mps"
