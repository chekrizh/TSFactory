"""forecast.py's disk cache of member forecasts ($TSF_MEMBER_CACHE, cached_member): what reuses an entry, what refits,
broken entries, refusals before an entry, and validate.py's use of it (dev test, not copied to tasks)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from test_forecast import window

HERE = Path(__file__).parent
OUT = ("forecast.csv", "methods.csv", "members.csv")
MODELS = [{"class": "NaiveDrift", "params": {}}, {"class": "NaiveMean", "params": {}}]
ENS = {"model": MODELS[0], "ensemble": {"models": MODELS, "combine": "inverse_error", "windows": 4}}


def run(d, recipe, cache, cwd=None, **env):
    """forecast.py on window d with recipe (beside the window, as a task's recipe is: not one of its input files):
    (stdout + stderr, {output file: bytes})."""
    rp = d.parent / "recipe.yaml"
    rp.write_text(yaml.safe_dump(recipe))
    for f in OUT:
        (d / f).unlink(missing_ok=True)
    r = subprocess.run([sys.executable, str(HERE / "forecast.py"), str(d)], capture_output=True, text=True, cwd=cwd,
                       env={**os.environ, "RECIPE": str(rp), "TSF_MEMBER_CACHE": str(cache), **env})
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout + r.stderr, {f: (d / f).read_bytes() for f in OUT if (d / f).exists()}


def hits(log):
    line = [x for x in log.splitlines() if x.startswith("forecast: ")][-1]
    return int(line.split(", ")[2].split()[0]) if "member cache" in line else 0


@pytest.fixture
def w(tmp_path):
    d = tmp_path / "w"
    d.mkdir()
    window(d, {"model": MODELS[1]})
    return d


def test_a_second_run_reuses_every_member_bit_for_bit(w, tmp_path):
    _, off = run(w, ENS, "off")
    log, cold = run(w, ENS, tmp_path / "c")
    assert hits(log) == 0 and cold == off
    log, warm = run(w, ENS, tmp_path / "c")
    assert hits(log) == 2 and warm == off  # both members, from the cache, the same bytes


def test_what_refits_and_what_reuses(w, tmp_path):
    c = tmp_path / "c"
    run(w, ENS, c)
    same = {"combine": {**ENS, "ensemble": {**ENS["ensemble"], "combine": "best"}},
            "post": {**ENS, "post": [{"clip_nonneg": {}}]},
            "tune of post": {**ENS, "post": [{"shrink_to_last": {"k": 0.0}}],
                             "tune": {"space": {"post.0.shrink_to_last.k": [0.0, 0.5]}, "windows": 2}},
            "order": {**ENS, "ensemble": {**ENS["ensemble"], "models": MODELS[::-1]}}}
    for why, r in same.items():
        log, _ = run(w, r, c)
        assert hits(log) >= 2, why
    other = {"seed": {**ENS, "seed": 1}, "series": {**ENS, "series": {"fill": "zero"}},
             "store windows": {**ENS, "ensemble": {**ENS["ensemble"], "windows": 3}},
             "no store": {**ENS, "ensemble": {**ENS["ensemble"], "combine": "mean"}}}
    for why, r in other.items():
        log, _ = run(w, r, c)
        assert hits(log) == 0, why
    for var in ({"TSF_KNOWN_FUTURE": "actual"}, {"TSF_CORES": "1"}):
        log, _ = run(w, ENS, c, **var)
        assert hits(log) == 0, var
    p = pd.read_csv(w / "past.csv")
    p.loc[0, "y"] += 1
    p.to_csv(w / "past.csv", index=False)
    log, _ = run(w, ENS, c)
    assert hits(log) == 0  # one value of the data


def test_a_broken_entry_or_folder_is_no_cache_and_no_error(w, tmp_path):
    c = tmp_path / "c"
    _, off = run(w, ENS, "off")
    run(w, ENS, c)
    for p in c.glob("*.pkl"):
        p.write_bytes(p.read_bytes()[:10])  # torn
    log, out = run(w, ENS, c)
    assert hits(log) == 0 and out == off
    (tmp_path / "file").write_text("")
    log, out = run(w, ENS, tmp_path / "file" / "c")  # a folder it cannot make
    assert out == off


def test_an_entry_under_another_name_is_not_used(w, tmp_path):
    c = tmp_path / "c"
    run(w, {"model": MODELS[0]}, c)
    run(w, {"model": MODELS[1]}, c)
    a, b = sorted(c.glob("*.pkl"))
    a.write_bytes(b.read_bytes())  # b's entry, under a's name
    log, _ = run(w, {"model": MODELS[0]}, c)
    log2, _ = run(w, {"model": MODELS[1]}, c)
    assert hits(log) + hits(log2) == 1


def test_verify_mode_stops_on_an_altered_entry(w, tmp_path):
    c = tmp_path / "c"
    run(w, {"model": MODELS[0]}, c)
    log, _ = run(w, {"model": MODELS[0]}, c, TSF_MEMBER_CACHE_VERIFY="1")  # refit equals the entry
    (p,) = c.glob("*.pkl")
    name, (out, val, how) = pd.read_pickle(p)
    out = {k: v + 1e-9 for k, v in out.items()}
    pd.to_pickle((name, (out, val, how)), p)
    r = subprocess.run([sys.executable, str(HERE / "forecast.py"), str(w)], capture_output=True, text=True,
                       env={**os.environ, "RECIPE": str(w.parent / "recipe.yaml"), "TSF_MEMBER_CACHE": str(c),
                            "TSF_MEMBER_CACHE_VERIFY": "1"})
    assert r.returncode and "differs from its entry" in r.stderr


def test_read_off_computes_and_writes_what_is_missing(w, tmp_path):
    c = tmp_path / "c"
    log, _ = run(w, ENS, c, TSF_MEMBER_CACHE_READ="0")
    assert hits(log) == 0 and len(list(c.glob("*.pkl"))) > 0
    log, _ = run(w, ENS, c, TSF_MEMBER_CACHE_READ="0")
    assert hits(log) == 0
    log, _ = run(w, ENS, c)
    assert hits(log) == 2


def test_a_model_that_failed_in_the_zero_run_is_refused_although_cached(w, tmp_path):
    task, c = tmp_path / "task", tmp_path / "c"
    (task / "recipes").mkdir(parents=True)
    (task / "zero/trees").mkdir(parents=True)
    rec = {"model": {"class": "LinearRegressionModel", "params": {"lags": 12}}}
    (task / "recipes/trees.yaml").write_text(yaml.safe_dump(rec))
    env = {"RECIPE": "recipes/trees.yaml", "TSF_MEMBER_CACHE": str(c)}
    r = subprocess.run([sys.executable, str(HERE / "forecast.py"), str(w)], cwd=task, capture_output=True,
                       text=True, env={**os.environ, **env})
    assert r.returncode == 0 and list(c.glob("*.pkl")), r.stderr[-1500:]
    (task / "zero/trees/results.json").write_text(json.dumps(
        {"models": [{"model": "LinearRegression", "status": "failed: test"}]}))
    r = subprocess.run([sys.executable, str(HERE / "forecast.py"), str(w)], cwd=task, capture_output=True,
                       text=True, env={**os.environ, **env})
    assert r.returncode and "failed in this family's zero run" in r.stderr


def test_a_script_that_runs_the_kit_in_its_own_process_gets_no_cache(w, tmp_path):
    """A free branch's script may import the kit and change its data or functions before forecast.main(): its code is
    not in the key, so only the kit's own forecast.py uses the cache (a script calling it as a subprocess still does)."""
    script = tmp_path / "free.py"
    c = tmp_path / "c"

    def go(shift):
        script.write_text(f"import sys\nsys.path.insert(0, {str(HERE)!r})\nimport forecast\norig = forecast.load\n"
                          "def load(wdir, meta, cfg):\n    data = orig(wdir, meta, cfg)\n"
                          "    for d in data.values():\n        if d['y'] is not None:\n"
                          f"            d['y'] = d['y'] + {shift}\n    return data\n"
                          "forecast.load = load\nforecast.main()\n")
        (tmp_path / "recipe.yaml").write_text(yaml.safe_dump({"model": MODELS[1]}))
        r = subprocess.run([sys.executable, str(script), str(w)], capture_output=True, text=True,
                           env={**os.environ, "RECIPE": str(tmp_path / "recipe.yaml"), "TSF_MEMBER_CACHE": str(c)})
        assert r.returncode == 0, r.stderr[-1500:]
        return pd.read_csv(w / "forecast.csv").y.iloc[0]
    assert go(100.0) - go(0.0) == 100.0
    assert not c.exists()


def test_a_tune_time_limit_reads_no_entry(w, tmp_path):
    """tune.timeout: a cached candidate is instant, so more candidates would fit in the limit than in a cold run (and
    in tsf reproduce): the choice would depend on the cache. Such a recipe is not cached."""
    c = tmp_path / "c"
    rec = {**ENS, "tune": {"space": {"post.0.shrink_to_last.k": [0.0, 0.5]}, "windows": 2, "timeout": 3600},
           "post": [{"shrink_to_last": {"k": 0.0}}]}
    run(w, rec, c)
    log, _ = run(w, rec, c)
    assert hits(log) == 0


def test_a_member_naming_a_file_is_not_cached(tmp_path, monkeypatch):
    import forecast
    monkeypatch.setattr(forecast, "KIT_MAIN", True)
    monkeypatch.setenv("TSF_MEMBER_CACHE", str(tmp_path / "c"))
    (tmp_path / "ckpt").write_text("")
    spec = {"class": "NaiveMean", "params": {"work_dir": str(tmp_path / "ckpt")}}
    assert forecast.member_disk_key(spec, {}, (), tmp_path) is None
    spec = {"class": "NaiveMean", "params": {"work_dir": str(tmp_path / "missing")}}
    assert forecast.member_disk_key(spec, {}, (), tmp_path) is not None


def validate(d, cache, **env):
    from test_validate_windows import first_days
    env = {"TSF_MEMBER_CACHE": str(cache), **env}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        out = []
        first_days(d, cuts=3, out=out)
        return out[0]
    finally:  # as it was: popping TSF_MEMBER_CACHE would hand later tests the person's own cache
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_the_validate_helper_leaves_the_cache_switch_as_it_was(tmp_path):
    assert os.environ.get("TSF_MEMBER_CACHE") == "off"  # conftest.py
    (tmp_path / "t").mkdir()
    validate(tmp_path / "t", tmp_path / "c", TSF_PARALLEL_WINDOWS="1")
    assert os.environ.get("TSF_MEMBER_CACHE") == "off"


def test_validate_reuses_members_across_checks_but_not_for_reproduce(tmp_path):
    c = tmp_path / "c"
    (tmp_path / "t").mkdir()
    validate(tmp_path / "t", c, TSF_PARALLEL_WINDOWS="1")
    n = len(list(c.glob("*.pkl")))
    assert n == 3  # one member, three windows
    assert validate(tmp_path / "t", c, TSF_PARALLEL_WINDOWS="1").count("from the member cache") == 3
    r = subprocess.run([sys.executable, str(HERE / "validate.py")], cwd=tmp_path / "t", capture_output=True, text=True,
                       env={**os.environ, "AUTOHELIX_CALL": "tsf-reproduce", "RECIPE": "r.yaml",
                            "TSF_MEMBER_CACHE": str(c), "TSF_PARALLEL_WINDOWS": "1"})  # as cli.py reproduce runs it
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "member cache" not in r.stdout and len(list(c.glob("*.pkl"))) == n  # refitted, nothing read or written


def test_validate_computes_the_first_window_when_it_sizes_the_others(tmp_path):
    c = tmp_path / "c"
    (tmp_path / "t").mkdir()
    validate(tmp_path / "t", c)
    log = validate(tmp_path / "t", c)  # parallel_windows from the machine: the first window shows its real peak
    assert log.count("from the member cache") == 2


def test_prune_keeps_the_newest_under_the_cap(tmp_path):
    sys.path.insert(0, str(HERE))
    src = (HERE / "validate.py").read_text()
    code = src[src.index("def prune("):src.index("def launch(")]
    ns = {"Path": Path, "contextlib": __import__("contextlib"), "time": __import__("time")}
    exec(code, ns)  # noqa: S102 - validate.py runs as a script; its prune alone
    for i in range(10):
        p = tmp_path / f"{i}.pkl"
        p.write_bytes(b"x" * 1000)
        os.utime(p, (i, i))
    ns["prune"](tmp_path, 5000 / 2**30)
    left = sorted(int(p.stem) for p in tmp_path.glob("*.pkl"))
    assert left == [6, 7, 8, 9]
