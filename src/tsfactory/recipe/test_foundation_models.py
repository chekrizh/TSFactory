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
    nine = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    own = {"Toto2Model": nine, "CiProtoModel": nine, "SimonsModel": nine}
    for e in fam.values():
        c = e["model"]["class"]
        if hasattr(fm, c):
            assert issubclass(getattr(fm, c), fm._Model)
            assert c not in own or e["quantiles"] == own[c]
    assert not fm.Toto2Model.covariates and fm.TimestralModel.covariates
    assert fm.SimonsModel.covariates and not fm.SimonsModel.past  # known covariates only


def test_cpu_only_models_take_no_gpu_slot_on_mps():
    """Timestral and ci-proto run on the CPU when the device is mps: the trainer says cpu (no GPU slot); Chronos-3 and
    Toto-2 use the GPU."""
    kw = {"input_chunk_length": (16, 64), "output_chunk_length": 4, "pl_trainer_kwargs": {"accelerator": "mps"}}
    assert fm.CiProtoModel(**kw).trainer_params["accelerator"] == "cpu"
    assert fm.TimestralModel(**kw).trainer_params["accelerator"] == "cpu"
    assert fm.Toto2Model(**kw).trainer_params["accelerator"] == "mps"
    assert fm.Chronos3Model(**kw).trainer_params["accelerator"] == "mps"


def copy_of(module):
    """A fresh module with the same globals: patch it without touching the real one."""
    import types
    m = types.ModuleType(module.__name__)
    m.__dict__.update(module.__dict__)
    return m


def test_chronos3_float32_patch_matches_the_float64_original():
    """On mps the observation count in context_scale_features is float32 (Apple's GPU has no float64): same values on
    the CPU, the module patched once (a second call changes nothing), the real module untouched."""
    tl = pytest.importorskip("chronos.chronos3.text_layers")
    m = copy_of(tl)
    fm.chronos3_float32(m)
    patched = m.context_scale_features
    assert patched is not tl.context_scale_features
    fm.chronos3_float32(m)
    assert m.context_scale_features is patched
    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, 300, generator=g).cumsum(-1)
    x[:5, : torch.randint(1, 200, (1,), generator=g).item()] = float("nan")  # rows that start late
    x[7, ::3] = float("nan")
    scale = x.nan_to_num().abs().mean(-1, keepdim=True) + 0.5
    a, b = tl.context_scale_features(x, scale), patched(x, scale)
    assert torch.allclose(a, b, rtol=1e-6, atol=0)


def test_chronos3_float32_patch_refuses_a_changed_package_function():
    """A package function other than the one the patch was written for fails loudly, naming the file."""
    tl = pytest.importorskip("chronos.chronos3.text_layers")
    m = copy_of(tl)

    def context_scale_features(context, scale):
        return context.to(torch.float64)
    m.context_scale_features = context_scale_features
    with pytest.raises(RuntimeError, match="text_layers.py"):
        fm.chronos3_float32(m)


def test_chronos3_patches_only_on_mps(monkeypatch):
    """Chronos3.load patches the package on mps, never on the CPU."""
    pytest.importorskip("chronos")
    import chronos
    calls = []
    monkeypatch.setattr(fm, "chronos3_float32", lambda m: calls.append(m.__name__))
    monkeypatch.setattr(chronos.BaseChronosPipeline, "from_pretrained", lambda hub, device_map: (hub, device_map))
    fm.Chronos3().load("org/c3", "cpu")
    assert calls == []
    fm.Chronos3().load("org/c3", "mps")
    assert calls == ["chronos.chronos3.text_layers"]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
def test_chronos3_forecasts_on_mps_as_on_cpu():
    """The real model (weights cached; skipped offline without them): mps forecasts equal the CPU's, loaded under the
    mps default device as Lightning's configure_model does."""
    try:
        cpu, mps = fm.Chronos3(), fm.Chronos3()
        cpu.load("amazon/chronos-3-base", "cpu")
        with torch.device("mps"):
            mps.load("amazon/chronos-3-base", "mps")
    except OSError as e:
        pytest.skip(f"no weights: {e}")
    t = torch.randn(4, 512, 1, generator=torch.Generator().manual_seed(1)).cumsum(1)
    a, b = cpu.predict(t, None, None, 24, LEVELS), mps.predict(t, None, None, 24, LEVELS)
    assert torch.allclose(a.cpu(), b.cpu(), rtol=1e-4, atol=1e-4)


class Counting(Fake):
    """Fake that records every load; its load draws a random number, as building a network does."""
    loads = []

    def load(self, hub, device):
        Counting.loads.append((hub, device))
        torch.rand(1)


class CountingModel(fm._Model):
    backend, hub_default = Counting, "org/count"


def counting(**kw):
    return CountingModel(input_chunk_length=(4, 16), output_chunk_length=5, likelihood=QuantileRegression(LEVELS),
                         pl_trainer_kwargs={"accelerator": "cpu", "enable_progress_bar": False, "logger": False}, **kw)


def fit_predict(m):
    m.fit(series())
    return m.predict(5, series=series(), predict_likelihood_parameters=True).values()


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.delenv("TSF_BACKEND_CACHE", raising=False)
    monkeypatch.delenv("TSF_BACKEND_KEEP", raising=False)
    fm.BACKENDS.clear()
    Counting.loads.clear()
    yield
    fm.BACKENDS.clear()


def test_one_load_per_backend_hub_and_device(fresh):
    """Every fit (tune candidates, inner windows) builds a new model: the weights are loaded once per process."""
    first = fit_predict(counting())
    for _ in range(3):
        assert np.array_equal(fit_predict(counting()), first)
    assert Counting.loads == [("org/count", "cpu")]


def test_another_hub_or_the_cache_off_loads_again(fresh, monkeypatch):
    fit_predict(counting())
    fit_predict(counting(hub_model_name="org/other"))
    assert Counting.loads == [("org/count", "cpu"), ("org/other", "cpu")]
    monkeypatch.setenv("TSF_BACKEND_CACHE", "off")
    fit_predict(counting())
    fit_predict(counting())
    assert len(Counting.loads) == 4


def test_a_backend_that_may_not_be_shared_loads_per_model(fresh, monkeypatch):
    monkeypatch.setattr(Counting, "share", False, raising=False)
    fit_predict(counting())
    fit_predict(counting())
    assert len(Counting.loads) == 2


def test_the_oldest_backend_is_dropped_beyond_the_bound(fresh, monkeypatch):
    import weakref
    monkeypatch.setenv("TSF_BACKEND_KEEP", "1")
    fit_predict(counting(hub_model_name="org/a"))
    gone = weakref.ref(next(iter(fm.BACKENDS.values())))
    fit_predict(counting(hub_model_name="org/b"))
    fit_predict(counting(hub_model_name="org/a"))
    assert [h for h, _ in Counting.loads] == ["org/a", "org/b", "org/a"]
    assert gone() is None and len(fm.BACKENDS) == 1


def test_loading_leaves_the_random_state_alone(fresh):
    """A load may draw random numbers (a network's initial weights): it must not move the generator that the seeded
    fit and predict use, so a forecast is the same whether its backend was loaded now or before."""
    torch.manual_seed(3)
    fm.backend_for(Counting, "org/count", "cpu")
    assert torch.equal(torch.rand(1), torch.manual_seed(3) and torch.rand(1))


def test_weights_load_once_directly_on_the_trainer_device(fresh):
    """No CPU copy first: the module loads when the trainer names its device (configure_model), on that device."""
    from types import SimpleNamespace
    m = counting()
    m.fit(series())
    mod = m.model
    assert Counting.loads == []  # building the module loads nothing
    mod._trainer = SimpleNamespace(strategy=SimpleNamespace(root_device=torch.device("meta")))
    mod.configure_model()
    assert Counting.loads == [("org/count", "meta")]


def test_a_fitted_model_drops_its_module_after_forecasting():
    """fit_predict frees a torch model's module (with a pretrained model's weights) once it has forecast."""
    import weakref

    import forecast
    m = counting()
    fit_predict(m)
    gone = weakref.ref(m.model)
    forecast.drop(m)
    assert gone() is None and m.model is None
