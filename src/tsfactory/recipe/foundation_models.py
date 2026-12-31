"""Pretrained (foundation) models that Darts 0.48.1 does not have, as Darts models: Chronos-3, Toto-2, iAmTime,
Timestral, ci-proto and Simons. Each is a darts FoundationModel (as darts' own TiRex2Model, which wraps the tirex-2 package),
so the kit treats them as the foundation models it has: the recipe names the class, QuantileRegression gives the
model's quantiles in one pass (forecast.py direct_quantiles), and fit() trains nothing.
A model is a small backend (load the package's model on a device; forecast one batch of Darts' windows) under one
shared Darts module. A new package model is one more backend and one zero_models.yaml line.
Zero-shot only: enable_finetuning is refused (none of these packages fine-tunes through Darts' trainer).
Backends import their package when they load, so the kit imports this file without them."""
import gc
import os
from collections import OrderedDict

import torch
from darts.models.forecasting.foundation_model import FoundationModel
from darts.models.forecasting.pl_forecasting_module import PLForecastingModule
from darts.utils.data.torch_datasets.utils import (
    PLModuleInput,
    PLModuleOutput,
    TorchTrainingSample,
)


def pick(q, native, levels):
    """q (..., len(native)) -> (..., len(levels)): the model's own levels only; others would be invented."""
    native = [round(float(x), 6) for x in native]
    missing = [x for x in levels if round(x, 6) not in native]
    if missing:
        raise ValueError(f"quantiles {missing} are not among the model's own levels {native}")
    return q[..., [native.index(round(x, 6)) for x in levels]]


def dicts(target, past, fut, h):
    """Chronos-3's and iAmTime's input: one dict per window; past covariates hold the past part of known ones too."""
    out = []
    for i in range(target.shape[0]):
        d = {"target": target[i, :, 0] if target.shape[-1] == 1 else target[i].T}  # iAmTime: 1-d when univariate
        cov = {}
        if past is not None:
            cov.update({f"p{j}": past[i, :, j] for j in range(past.shape[-1])})
        if fut is not None:
            cov.update({f"f{j}": fut[i, :-h, j] for j in range(fut.shape[-1])})
            d["future_covariates"] = {f"f{j}": fut[i, -h:, j] for j in range(fut.shape[-1])}
        if cov:
            d["past_covariates"] = cov
        out.append(d)
    return out


# sha256 of chronos/chronos3/text_layers.py context_scale_features' source, the one chronos3_float32 was written for
C3_SCALE_FEATURES = "082eaa7105520e80c3ba9fd7a53763d1830c349a56ebc4bbbfe464eb41faf7d3"


def chronos3_float32(m):
    """Chronos-3's context_scale_features (module m) counts each row's observations in float64 on the model's device,
    which Apple's GPU lacks: run the same source with float32 there (an integer count, exact below 2**24; the window
    fractions are powers of two). Once per module; a changed package function is refused, not patched."""
    import hashlib
    import inspect
    if getattr(m.context_scale_features, "float32", False):
        return
    src = inspect.getsource(m.context_scale_features)
    if hashlib.sha256(src.encode()).hexdigest() != C3_SCALE_FEATURES:
        raise RuntimeError(f"{m.__file__}: context_scale_features is not the one the mps float32 patch was written for "
                           "(chronos-forecasting changed); check it and update foundation_models.chronos3_float32")
    # the source is the hash-checked one; its caller looks it up by module global, so this replaces it
    exec(src.replace("torch.float64", "torch.float32"), m.__dict__)  # noqa: S102
    m.context_scale_features.float32 = True


class Chronos3:
    """amazon/chronos-3-* (chronos-forecasting 3.x): known and past covariates, any quantile level."""
    mps = True

    def load(self, hub, device):
        from chronos import BaseChronosPipeline
        if device == "mps":
            from chronos.chronos3 import text_layers
            chronos3_float32(text_layers)
        with torch.device("cpu"):  # its buffers start in float64 (model.py initial_buffers); device_map moves them
            self.pipe = BaseChronosPipeline.from_pretrained(hub, device_map=device)

    def predict(self, target, past, fut, h, levels):
        q, _ = self.pipe.predict_quantiles(dicts(target, past, fut, h), prediction_length=h, quantile_levels=levels)
        return torch.stack(q)  # (B, C, h, N)


class IAmTime:
    """anishsaha/iAmTime-*-forecast (github anishsaha12/iamtime, installed without its deps): known and past
    covariates, any quantile level. Built and loaded by hand: transformers 5's from_pretrained re-initialises its
    embeddings and leaves its non-persistent buffers (quantiles, rope inv_freq) unset, which forecasts nonsense with
    no error (checked against transformers 4.57: same weights, MAE 0.22 vs 2.55 on a sine)."""
    mps = True

    def load(self, hub, device):
        from huggingface_hub import hf_hub_download
        from iAmTime.model import iAmTimeModel
        from iAmTime.pipeline import iAmTimePipeline
        from safetensors.torch import load_file
        from transformers import AutoConfig
        m = iAmTimeModel(AutoConfig.from_pretrained(hub))
        m.load_state_dict(load_file(hf_hub_download(hub, "model.safetensors")), strict=True)
        self.pipe = iAmTimePipeline(model=m.to(device).eval())

    def predict(self, target, past, fut, h, levels):
        b, _, c = target.shape  # univariate: each component is its own window, with the same covariates
        flat = target.permute(0, 2, 1).reshape(b * c, -1, 1)
        rep = (lambda x: None if x is None else x.repeat_interleave(c, 0))
        q, _ = self.pipe.predict_quantiles(dicts(flat, rep(past), rep(fut), h), prediction_length=h,
                                           quantile_levels=levels)
        q = torch.stack(list(q)) if isinstance(q, (list, tuple)) else torch.as_tensor(q)
        return q.reshape(b, c, h, len(levels))


class Toto2:
    """Datadog/Toto-2.0-* (toto-2): no covariates (Datadog plans them), its 9 levels 0.1..0.9."""
    mps = True

    def load(self, hub, device):
        from toto2 import Toto2Model
        self.net = Toto2Model.from_pretrained(hub).to(device).eval()

    def predict(self, target, past, fut, h, levels):
        x = target.permute(0, 2, 1).to(next(self.net.parameters()).device)  # (B, C, L), forecast jointly
        mask = ~torch.isnan(x)
        q = self.net.forecast({"target": torch.nan_to_num(x), "target_mask": mask,
                               "series_ids": torch.zeros(x.shape[:2], dtype=torch.long, device=x.device)},
                              horizon=h, has_missing_values=bool((~mask).any()))  # (Q, B, C, h)
        return pick(q.permute(1, 2, 3, 0), self.net.output_head.knots, levels)


class Timestral:
    """mistralai/Timestral-* (github mistralai/timestral): known and past covariates, its 21 levels."""
    mps = False

    def load(self, hub, device):
        from timestral import TimestralForecaster
        self.f = TimestralForecaster.from_pretrained(hub, device=device)

    def predict(self, target, past, fut, h, levels):
        out = self.f.forecast(target.permute(0, 2, 1), prediction_length=h,
                              past_covariates=None if past is None else past.permute(0, 2, 1),
                              known_covariates=None if fut is None else fut.permute(0, 2, 1))
        return pick(torch.as_tensor(out.quantiles), out.quantile_levels, levels)  # (B, C, h, N)


class CiProto:
    """ContinuousIntelligence/ci-proto (continuousintelligence): known and past covariates, its 9 levels 0.1..0.9.
    One window per call: in one call ci-proto treats the rows as series of one panel and pools them (its TTA)."""
    mps = False

    def load(self, hub, device):
        from continuousintelligence import load_model
        self.f = load_model(hub, device=device)

    def predict(self, target, past, fut, h, levels):
        out = []
        for i in range(target.shape[0]):  # ponytail: a loop over windows; batch them if ci-proto gets slow
            q = self.f.forecast(target[i].T, horizon=h,
                                past_covariates=None if past is None else past[i].T,
                                future_covariates=None if fut is None else fut[i].T)  # (C, Q, h)
            out.append(q.permute(0, 2, 1))
        return pick(torch.stack(out), self.f.quantiles.tolist(), levels)


class Simons:
    """abel-lab/Simons-* (simons-forecasting): known covariates only (it drops past ones), its 9 levels 0.1..0.9."""
    mps = False  # computes in float64

    def load(self, hub, device):
        from simons import Simons as Net
        self.net = Net.from_pretrained(hub, device=device)

    def predict(self, target, past, fut, h, levels):
        q = self.net.forecast(target.permute(0, 2, 1), horizon=h,  # [B, C, L] -> [B, C, h, 9]
                              covariates=None if fut is None else fut.permute(0, 2, 1))  # [B, X, L + h]
        return pick(torch.as_tensor(q).float(), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], levels)


BACKENDS = OrderedDict()  # (backend class, hub, device it loaded on) -> loaded backend, least recently used first


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def backend_for(cls, hub, device):
    """A loaded backend of cls for hub on device, loaded once per process: every fit builds a new model (tune
    candidates, inner windows, members), and fit() trains nothing here (enable_finetuning is refused) and forward()
    runs without gradients, so one loaded backend forecasts for all of them. Timestral, Simons and ci-proto load on the
    CPU when the device is mps (float64, or no mps in the package). The load runs on its own random state, so a
    forecast does not depend on whether its backend was loaded in this fit or an earlier one. At most $TSF_BACKEND_KEEP
    (default 4) backends stay loaded, the least recently used dropped first. TSF_BACKEND_CACHE=off, or share = False on
    a backend, loads one per model, as before 0.12."""
    dev = "cpu" if device == "mps" and not cls.mps else device
    key, share = (cls, hub, dev), getattr(cls, "share", True) and os.environ.get("TSF_BACKEND_CACHE") != "off"
    if share and key in BACKENDS:
        BACKENDS.move_to_end(key)
        return BACKENDS[key]
    b = cls()
    gpus = list(range(torch.cuda.device_count())) if dev == "cuda" else []
    with torch.random.fork_rng(devices=gpus), torch.device(dev):  # configure_model runs under the trainer's device
        b.load(hub, dev)
    if share:
        BACKENDS[key] = b
        if len(BACKENDS) > max(1, int(os.environ.get("TSF_BACKEND_KEEP") or 4)):
            BACKENDS.popitem(last=False)
            free()
    return b


class _Module(PLForecastingModule):
    def __init__(self, backend, hub, **kwargs):
        super().__init__(**kwargs)
        self.backend_cls, self.hub, self.backend, self.device_type = backend, hub, None, None  # loaded in
        # configure_model, when the trainer has named the device: once, on it (no CPU copy first)
        self._levels = self.likelihood.quantiles if self.likelihood else [0.5]
        self._h = (self.output_chunk_length or 0) + self.output_chunk_shift

    def _load(self, device):
        self.backend, self.device_type = backend_for(self.backend_cls, self.hub, device), device

    def configure_model(self):
        dev = self.trainer.strategy.root_device.type if self._trainer is not None else "cpu"
        if dev != self.device_type:
            self._load(dev)

    @torch.no_grad()
    def forward(self, x_in: PLModuleInput) -> PLModuleOutput:
        target, past = x_in.past_target, x_in.past_covariates  # (B, L, C), (B, L, X)
        fut = None
        if x_in.future_covariates is not None:  # known covariates over L + S + T; the output shift has none
            gap = torch.full((target.shape[0], self.output_chunk_shift, x_in.future_covariates.shape[-1]), float("nan"),
                             device=target.device, dtype=target.dtype)
            fut = torch.cat((x_in.historic_future_covariates, gap, x_in.future_covariates), dim=1)
        if self.backend is None:  # no trainer configured it
            self._load("cpu")
        cpu = (lambda x: None if x is None else x.detach().float().cpu())  # packages move inputs to their device
        q = self.backend.predict(cpu(target), cpu(past), cpu(fut), self._h, self._levels)  # (B, C, S + T, N)
        q = torch.as_tensor(q).to(device=target.device, dtype=target.dtype).permute(0, 2, 1, 3)
        return PLModuleOutput(prediction=q[:, self.output_chunk_shift:])


class _Model(FoundationModel):
    backend, hub_default, covariates, past = None, None, True, True

    def __init__(self, input_chunk_length, output_chunk_length, output_chunk_shift=0, likelihood=None,
                 hub_model_name=None, **kwargs):
        if kwargs.get("enable_finetuning"):
            raise ValueError(f"{type(self).__name__}: zero-shot only, no fine-tuning")
        self._hub = hub_model_name or self.hub_default
        super().__init__(**kwargs)
        if not self.backend.mps and self.trainer_params.get("accelerator") == "mps":  # it runs on the CPU there: say
            self.trainer_params["accelerator"] = "cpu"  # so, so that it takes no GPU slot (forecast.gpu_slot)

    @property
    def supports_past_covariates(self):
        return self.covariates and self.past

    @property
    def supports_future_covariates(self):
        return self.covariates

    def _create_model(self, train_sample: TorchTrainingSample) -> PLForecastingModule:
        return _Module(self.backend, self._hub, **self.pl_module_params)


class Chronos3Model(_Model):
    backend, hub_default = Chronos3, "amazon/chronos-3-base"


class Toto2Model(_Model):
    backend, hub_default, covariates = Toto2, "Datadog/Toto-2.0-1B", False


class IAmTimeModel(_Model):
    backend, hub_default = IAmTime, "anishsaha/iAmTime-base-forecast"


class TimestralModel(_Model):
    backend, hub_default = Timestral, "mistralai/Timestral-209M"


class CiProtoModel(_Model):
    backend, hub_default = CiProto, "ContinuousIntelligence/ci-proto"


class SimonsModel(_Model):
    backend, hub_default, past = Simons, "abel-lab/Simons-178M", False
