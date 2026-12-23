"""zero_run.context_for and score_foundation: how much history each foundation model sees (settings.yaml
foundation_context), with a fake one-window probe and a fake full run (dev test, not copied)."""
import json

import pytest
import yaml
import zero_run as zr

RECIPE = {"model": {"class": "Chronos2Model", "params": {"input_chunk_length": [16, 512], "output_chunk_length": 6}}}
ENTRY = {"context": 8192, "model": RECIPE["model"]}


def fake_probe(seconds=None, fails=()):
    """probe(recipe, label): seconds per context (default 1 s), 'failed: ...' at the contexts in fails."""
    calls = []

    def probe(recipe, label):
        n = recipe["model"]["params"]["input_chunk_length"][1]
        assert n == label
        calls.append(n)
        if n in fails:
            return "failed: OutOfMemoryError: MPS backend out of memory", None
        return "ok", (seconds or {}).get(n, 1.0)
    return probe, calls


def ctx(mode="auto", longest=20000, entry=ENTRY, recipe=RECIPE, cost=4, cheap=60, **kw):
    probe, calls = fake_probe(**kw)
    n, why, below = zr.context_for("Chronos-2", entry, recipe, {"foundation_context": mode,
                                                                 "foundation_context_cost": cost,
                                                                 "foundation_context_cheap_seconds": cheap},
                                   longest, probe)
    return n, why, below, calls


def test_short_history_keeps_the_recipe_as_it_is_and_probes_nothing():
    n, why, below, calls = ctx(longest=400)
    assert (n, below, calls) == (512, [], [])
    assert "400 points" in why
    assert zr.with_context(RECIPE, n) is RECIPE  # the same recipe: same forecasts as before this setting


def test_default_is_the_longest_series_up_to_the_model_and_the_tested_limit():
    assert ctx(longest=3000)[:2] == (3000, "the longest series has 3000 points")
    assert ctx(longest=20000)[0] == 8192
    small = {**ENTRY, "context": 2048}
    assert ctx(longest=20000, entry=small)[:2] == (2048, "the model's limit is 2048")
    assert ctx(longest=20000, entry={**ENTRY, "context": None})[0] == 8192  # no stated limit: the tested one


def test_context_plus_horizon_models_leave_room_for_the_horizon():
    r = {"model": {"class": "PatchTSTFMModel", "params": {"input_chunk_length": [16, 512], "output_chunk_length": 48}}}
    assert ctx(longest=20000, recipe=r, entry={"context": 8192})[0] == 8192 - 48


def test_a_failing_context_steps_down_the_ladder():
    n, why, below, calls = ctx(fails=(8192, 4096))
    assert n == 2048 and below == [512]
    assert calls == [512, 8192, 4096, 2048]
    assert "8192 failed" in why and "4096 failed" in why and "OutOfMemoryError" in why
    n, why, _, calls = ctx(fails=(8192, 4096, 2048))
    assert n == 512 and "2048 failed" in why
    n, why, _, _ = ctx(longest=5000, fails=(5000,))  # the ladder starts below the target
    assert n == 4096 and "5000 failed" in why


def test_auto_falls_back_to_512_when_every_long_context_costs_too_much_here():
    n, why, below, calls = ctx(seconds={512: 10.0, 8192: 50.0, 4096: 50.0, 2048: 50.0}, cheap=0)
    assert (n, below) == (512, [])
    assert calls == [512, 8192, 8192, 4096, 4096, 2048, 2048]  # each measured once more: the first may include a download
    assert "5.0x" in why and "foundation_context: long" in why
    assert "foundation_context_cost" in why and "foundation_context_cheap_seconds" in why
    assert ctx(seconds={512: 10.0, 8192: 50.0}, cost=6, cheap=0)[0] == 8192  # the limit is a setting
    assert ctx(seconds={512: 10.0, 8192: 39.0}, cheap=0)[0] == 8192


def test_a_long_context_that_costs_little_in_seconds_passes():
    n, _, _, calls = ctx(seconds={512: 10.0, 8192: 45.0})  # 4.5x, but 35 s more <= 60 s
    assert (n, calls) == (8192, [512, 8192])


def test_a_too_expensive_context_steps_down_the_ladder():
    n, why, below, calls = ctx(seconds={512: 108.0, 8192: 1053.0, 4096: 300.0, 2048: 150.0})
    assert n == 4096 and below == [2048, 512]
    assert calls == [512, 8192, 4096]  # 8192 is 9.8x, far over 2 x 4: not measured again
    assert "8192 takes 9.8x" in why


def test_the_probe_is_retried_only_near_the_limit():
    assert ctx(seconds={512: 10.0, 8192: 100.0})[3] == [512, 8192, 4096]  # 10x > 8x: no retry
    assert ctx(seconds={512: 20.0, 8192: 120.0})[3] == [512, 8192, 8192, 4096]  # 6x, 100 s more: once more


def test_long_has_no_cost_limit_and_goes_to_the_models_own_limit():
    n, why, below, calls = ctx("long", longest=40000, seconds={512: 1.0, 8192: 100.0}, entry={**ENTRY, "context": 32768})
    assert n == 32768 and 512 not in calls  # no cost measurement at 512
    assert below == [8192, 4096, 2048, 512]


def test_short_is_512_without_probing():
    n, why, below, calls = ctx("short")
    assert (n, calls) == (512, []) and "short" in why


def test_an_unknown_mode_stops():
    with pytest.raises(SystemExit, match="foundation_context"):
        ctx("longest")


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(zr, "ROOT", tmp_path)
    o = tmp_path / "zero" / "foundation"
    for d in ("recipes", "runs", "logs"):
        (o / d).mkdir(parents=True)
    return o


def fake_score(scores, fail_at=()):
    """zero_run.score: writes the files a scored model leaves; score per context, failed at the contexts in fail_at."""
    def score(out, name, recipe):
        n = recipe["model"]["params"]["input_chunk_length"][1]
        (out / "recipes" / f"{name}.yaml").write_text(yaml.safe_dump(recipe))
        if n in fail_at:
            return {"model": name, "status": "failed: RuntimeError: killed", "score": None}
        (out / "runs" / f"{name}.json").write_text(json.dumps({"valid_score": scores[n]}))
        (out / "runs" / f"{name}.pool.csv").write_text(f"{n}\n")
        return {"model": name, "status": "ok", "score": scores[n], "res": {"valid_score": scores[n]}}
    return score


def test_a_full_run_that_fails_long_goes_down_the_ladder(out, monkeypatch):
    monkeypatch.setattr(zr, "score", fake_score({4096: 0.8}, fail_at=(8192,)))
    probe, _ = fake_probe()
    row = zr.score_foundation(out, "Chronos-2", ENTRY, RECIPE, {"foundation_context": "auto"}, 20000, probe)
    assert (row["context"], row["score"]) == (4096, 0.8)
    assert "8192 failed on all windows" in row["context_why"]


@pytest.mark.parametrize("short_score, winner", [(0.7, 512), (0.9, 8192)])
def test_choose_scores_both_and_the_better_keeps_the_models_name(out, monkeypatch, short_score, winner):
    monkeypatch.setattr(zr, "score", fake_score({512: short_score, 8192: 0.8}))
    probe, calls = fake_probe()
    row = zr.score_foundation(out, "Chronos-2", ENTRY, RECIPE, {"foundation_context": "choose"}, 20000, probe)
    assert 512 not in calls  # no cost limit: both are scored on every window
    assert row["context"] == winner and row["model"] == "Chronos-2"
    loser = 8192 if winner == 512 else 512
    kept = yaml.safe_load((out / "recipes" / "Chronos-2.yaml").read_text())
    assert kept["model"]["params"]["input_chunk_length"][1] == winner
    assert (out / "runs" / "Chronos-2.pool.csv").read_text() == f"{winner}\n"
    assert (out / "runs" / f"Chronos-2-context-{loser}.pool.csv").read_text() == f"{loser}\n"
    assert "choose" in row["context_why"]


def test_results_table_says_each_models_context_and_why(out):
    res = {"family": "foundation", "windows": 13, "simple_baselines": None, "best": "Chronos-2", "metric": "MASE",
           "models": [{"model": "Chronos-2", "class": "Chronos2Model", "score": 0.8, "spread": 0.1, "minutes": 1.0,
                       "status": "ok", "context": 4096, "context_why": "8192 failed (OutOfMemoryError)"}]}
    zr.write_table(out, res)
    md = (out / "RESULTS.md").read_text()
    assert "- Chronos-2: context 4096, because 8192 failed (OutOfMemoryError)" in md


def test_a_stated_limit_above_8192_is_the_cap_and_the_ladder_starts_there():
    big = {**ENTRY, "context": 15360}
    assert ctx(longest=20000, entry=big)[:2] == (15360, "the model's limit is 15360")
    assert ctx(longest=12000, entry=big)[0] == 12000  # still no longer than the longest series
    n, _, below, calls = ctx(longest=20000, entry=big, fails=(15360,))
    assert (n, below, calls) == (8192, [4096, 2048, 512], [512, 15360, 8192])
    r = {"model": {"class": "TimesFM2p5Model", "params": {"input_chunk_length": [16, 512], "output_chunk_length": 128}}}
    assert ctx(longest=20000, recipe=r, entry={"context": 16384})[0] == 16384 - 128  # with the horizon


def zero_recipe(name, horizon):
    base = yaml.safe_load((zr.HERE / "train_config.yaml").read_text())
    entry = yaml.safe_load((zr.HERE / "zero_models.yaml").read_text())["foundation"][name]
    return entry, zr.recipe_for(entry, base, {"horizon": horizon, "seasonality": 24}, "foundation")


@pytest.mark.parametrize("horizon, ocl", [(48, 48), (128, 128), (168, 128), (720, 128)])
def test_timesfm_2_5_uses_its_short_head_and_steps_past_128(horizon, ocl):
    p = zero_recipe("TimesFM-2.5", horizon)[1]["model"]["params"]
    assert not p.get("use_longer_projection_head") and p["output_chunk_length"] == ocl


@pytest.mark.parametrize("horizon, ocl", [(48, 48), (168, 176), (8, 16), (160, 160)])
def test_patch_models_forecast_whole_patches_and_leave_room_for_them(horizon, ocl):
    entry, r = zero_recipe("PatchTST-FM", horizon)
    assert r["model"]["params"]["output_chunk_length"] == ocl
    assert zr.context_target(entry, r, "auto", 20000)[0] == 8192 - ocl


@pytest.mark.parametrize("horizon, ocl, long_head", [(48, 48, False), (128, 128, False), (168, 168, True)])
def test_timesfm_2_5_keeps_its_long_head_for_quantiles_past_128(horizon, ocl, long_head):
    # forecast.py reads quantiles from the head (predict_likelihood_parameters), which Darts allows only for
    # n <= output_chunk_length: past 128 steps the short head's steps cannot give them (ENTSO-E, horizon 168, 12.2026)
    base = yaml.safe_load((zr.HERE / "train_config.yaml").read_text())
    entry = yaml.safe_load((zr.HERE / "zero_models.yaml").read_text())["foundation"]["TimesFM-2.5"]
    meta = {"horizon": horizon, "seasonality": 24, "quantile_levels": [0.1, 0.5, 0.9]}
    p = zr.recipe_for(entry, base, meta, "foundation")["model"]["params"]
    assert bool(p.get("use_longer_projection_head")) == long_head and p["output_chunk_length"] == ocl
