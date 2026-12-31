"""tsf errors: which champions are analysed and on which forecasts, the pinned skill, the code checks of the analysts'
and the summary's files, and ERRORS.md; the agents and the skill's report are stood in for (no model, no network)."""
import argparse
import csv
import hashlib
import io
import json
import re
import tarfile
import threading
import time

import pytest
import yaml
from test_report import add_pool, make_task

from tsfactory import cli, errors
from tsfactory import errors_check as check

ZONES = ["zone", "condition", "idea", "direction", "share_rows", "share_scaled_err", "lift", "n_windows", "rows"]


def pool(path, cuts=("2020-01-10", "2020-01-20"), level=10.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ["window,cut,id,timestamp,step,target,actual,forecast"]
    rows += [f"w{k},{c},1,{c[:8]}{int(c[8:]) + s:02d},{s},y,{level + s},{level}" for k, c in enumerate(cuts)
             for s in (1, 2)]
    path.write_text("\n".join(rows) + "\n")


def branch_iteration(t, family, it):
    """A branch run's accepted iteration `it` as branch_runs reads it, with its own pool.csv."""
    d = next(t.glob(f".autohelix/runs/*-{family}"))
    out = d / "iterations" / f"{it:03d}" / "observe/pipeline/output"
    pool(out / "pool.csv", level=20.0 + it)
    (out / "valid_results.json").write_text("{}")


def finished(tmp_path):
    """A reported task: statistical from its zero run, trees from its branch (iteration 2), the trees branch the
    champion; every result with its own pool.csv, and a decoy output/pool.csv (the last validated recipe)."""
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.29), "trees": ("RF", 1.71)},
                  {"trees": [1.39, 1.2]}, {"seasonal_naive": 1.68})
    (t / "data/task.json").write_text(json.dumps({
        "task_name": "x", "id_column": "id", "timestamp_column": "timestamp", "target_columns": ["y"], "freq": "D",
        "horizon": 2, "seasonality": 1, "metric": "MASE", "known_dynamic_columns": ["promo"],
        "history_end": "2020-01-22"}))
    (t / "data/history.csv").write_text("id,timestamp,y,promo\n1,2020-01-01,5,0\n1,2020-01-02,6,1\n")
    for fam, model in (("statistical", "AutoTheta"), ("trees", "RF")):
        pool(t / "zero" / fam / "runs" / f"{model}.pool.csv", level=1.0 if fam == "trees" else 2.0)
    branch_iteration(t, "trees", 2)
    pool(t / "output/pool.csv", level=99.0)
    (t / "autohelix/prep").mkdir(parents=True)
    (t / "autohelix/prep/config.yaml").write_text(yaml.safe_dump({"agent": {"cli": "claude-code", "timeout": "2h"}}))
    cli.report(t)
    return t


def test_the_pin_is_a_tag_and_a_sha256_of_its_archive():
    tag, sha, repo = errors.pin()
    assert re.fullmatch(r"v\d+\.\d+\.\d+", tag)
    assert re.fullmatch(r"[0-9a-f]{64}", sha)
    assert repo == "https://github.com/chekrizh/forecast-error-analysis"


def archive(tmp_path, tag):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, text in (("SKILL.md", "# the skill\n"), ("scripts/fea_report.py", "print(1)\n")):
            data = text.encode()
            info = tarfile.TarInfo(f"forecast-error-analysis-{tag[1:]}/skills/forecast-error-analysis/{name}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    p = tmp_path / "a.tar.gz"
    p.write_bytes(buf.getvalue())
    return p, hashlib.sha256(buf.getvalue()).hexdigest()


def test_the_skill_is_downloaded_once_and_only_with_the_pinned_sha256(tmp_path):
    tag = errors.pin()[0]
    arc, sha = archive(tmp_path, tag)
    with pytest.raises(cli.Failed, match="sha256"):
        errors.skill_dir(url=arc.as_uri(), sha="0" * 64, root=tmp_path / "cache")
    assert not (tmp_path / "cache/skills" / f"forecast-error-analysis-{tag}").exists()
    d = errors.skill_dir(url=arc.as_uri(), sha=sha, root=tmp_path / "cache")
    assert d == tmp_path / "cache/skills" / f"forecast-error-analysis-{tag}"
    assert (d / "SKILL.md").read_text() == "# the skill\n" and (d / "scripts/fea_report.py").exists()
    arc.unlink()  # a second call reuses it
    assert errors.skill_dir(url=arc.as_uri(), sha=sha, root=tmp_path / "cache") == d


def test_champions_are_every_result_on_its_own_forecasts(tmp_path):
    t = finished(tmp_path)
    chs = {c["name"]: c for c in errors.champions(t)}
    assert set(chs) == {"statistical", "trees"}
    assert chs["trees"]["final"] and not chs["statistical"]["final"]
    assert chs["trees"]["score"] == 1.2 and "iterations/002/" in str(chs["trees"]["pool"])
    assert chs["statistical"]["pool"] == t / "zero/statistical/runs/AutoTheta.pool.csv"
    assert all(c["pool"] != t / "output/pool.csv" for c in chs.values())  # never the last validated recipe's
    assert [c["name"] for c in errors.champions(t, ["trees"])] == ["trees"]


def test_settings_switch_the_step_off_or_narrow_it(tmp_path):
    t = finished(tmp_path)
    assert errors.settings_champions(t) == "all"  # default, also in a task made before the setting
    (t / "settings.yaml").write_text("error_analysis: false\n")
    assert errors.settings_champions(t) is None
    assert errors.run(t, None) is False and not (t / "errors").exists()
    (t / "settings.yaml").write_text("error_analysis: {champions: [ensemble, trees]}\n")
    assert errors.settings_champions(t) == ["ensemble", "trees"]


def analysis(d, zones=("PAYDAY", "HOLIDAY"), kinds="ABD", nulls=("NULL-1", "NULL-2")):
    """errors/<champion>/ as an analyst writes it."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "ANALYSIS.md").write_text("# Analysis\n")
    with open(d / "zones.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ZONES)
        for i, z in enumerate(zones):
            w.writerow([z, f"cond {z}", f"the model does not know {z}", "under", 0.3, 0.4 - i / 10, 1.5, 6, 100])
    fs = [{"id": f"{z}-F{k + 1}", "zone": z, "kind": kind, "idea": "i", "spec": "s",
           "external_data": "public calendar" if kind == "D" else None, "oracle": False, "not_checked_on": None}
          for z in zones for k, kind in enumerate(kinds)]
    fs += [{"id": n, "zone": "NULL", "kind": "A", "idea": "noise", "spec": "s", "external_data": None,
            "oracle": False, "not_checked_on": "2020-02-01..2020-02-02" if n == "NULL-2" else None} for n in nulls]
    (d / "forms.json").write_text(json.dumps(fs))


def test_the_analysis_check_passes_a_complete_analysis_and_names_what_is_missing(tmp_path):
    analysis(tmp_path / "ok")
    assert check.analysis(tmp_path / "ok") == []
    analysis(tmp_path / "bad", kinds="AAB", nulls=("NULL-1",))
    bad = "\n".join(check.analysis(tmp_path / "bad"))
    assert "lacks the null form NULL-2" in bad and "zone PAYDAY: 3 form(s) of 2 kind(s)" in bad
    (tmp_path / "ok/forms.json").write_text(json.dumps([{"id": "X-F1"}]))
    assert "lacks the key(s) zone, kind" in "\n".join(check.analysis(tmp_path / "ok"))
    want = f"missing file(s) in {tmp_path / 'none'}: ANALYSIS.md, zones.csv, forms.json"
    assert check.analysis(tmp_path / "none") == [want]


def test_the_summary_check_finds_a_lost_or_invented_zone(tmp_path):
    analysis(tmp_path / "trees")
    analysis(tmp_path / "statistical", zones=("PAYDAY",))
    s = {"common": [{"name": "paydays", "seen": "x", "zones": [{"champion": "trees", "zone": "PAYDAY"},
                                                               {"champion": "statistical", "zone": "PAYDAY"}]}],
         "own": {"trees": [{"zone": "QUAKE"}]}}
    (tmp_path / "summary.json").write_text(json.dumps(s))
    bad = check.summary(tmp_path, ["statistical", "trees"])
    assert bad == ["zone HOLIDAY of trees is in no common error and not in trees's own errors",
                   "own errors of trees: QUAKE is not a zone of trees (its zones.csv)"]
    s["own"]["trees"] = [{"zone": "HOLIDAY"}]
    (tmp_path / "summary.json").write_text(json.dumps(s))
    assert check.summary(tmp_path, ["statistical", "trees"]) == []


def stand_ins(monkeypatch, t, broken=()):
    """The skill's report and the agents, stood in for: each analyst writes a complete analysis (one in `broken` an
    incomplete one, twice); the summary agent puts PAYDAY of every champion in one common error."""
    def fea(t_, env, c, ctx):
        d = t_ / "errors" / c["name"]
        d.mkdir(parents=True)
        errors.shutil.copy(c["pool"], d / "pool.csv")
        (d / "fea").mkdir()
        (d / "fea/report.md").write_text("- **Against the seasonal naive (lag 1):** model MASE 1.2\n"
                                         "Concentration: the worst 10% of series carry 30%.\nPer origin MASE: a 1\n")
        return {"reproduced": c["name"] != "statistical" or "statistical" not in broken, "why": "stated not reproduced"}

    calls = []

    def run_agents(t_, env, configs, roles, parallel):
        calls.append((configs, roles))
        for cfg in configs:
            if cfg == errors.SUMMARY:
                names = sorted(p.parent.name for p in (t_ / "errors").glob("*/zones.csv")
                               if not check.analysis(p.parent))
                s = {"common": [{"name": "paydays", "seen": "after payday under", "zones": [
                    {"champion": n, "zone": "PAYDAY", "nuance": f"{n} nuance"} for n in names]}],
                     "own": {n: [{"zone": "HOLIDAY", "seen": "holiday under"}] for n in names}}
                (t_ / "errors/summary.json").write_text(json.dumps(s))
            else:
                name = cfg[len(errors.ANALYST) + 1:]
                analysis(t_ / "errors" / name, kinds="AAB" if name in broken else "ABD")
        cli.commit(t_, "agents", "errors")

    monkeypatch.setattr(errors, "fea", fea)
    monkeypatch.setattr(errors, "run_agents", run_agents)
    monkeypatch.setattr(errors, "skill_dir", lambda: t / "kit")  # any folder: copied into the task
    return calls


def frozen(t):
    """What report() wrote: RESULT.md, champion/ (score.json included)."""
    return {p.relative_to(t): p.read_bytes() for p in [t / "RESULT.md", *sorted((t / "champion").rglob("*"))]
            if p.is_file()}


def test_the_step_writes_errors_and_leaves_the_report_as_it_was(tmp_path, monkeypatch):
    t = finished(tmp_path)
    before = frozen(t)
    calls = stand_ins(monkeypatch, t)
    assert errors.run(t, None) is True
    after = frozen(t)
    res = after.pop(errors.Path("RESULT.md")).decode()
    assert res.startswith(before.pop(errors.Path("RESULT.md")).decode().rstrip("\n") + "\n\n" + errors.RESULT_LINE)
    assert after == before  # champion/ and score.json byte for byte
    assert calls[0][1] == {"error-analyst-statistical": "error-analyst", "error-analyst-trees": "error-analyst"}
    md = (t / "errors/ERRORS.md").read_text()
    assert md.startswith("# Error analysis: x\n\nChampions analysed: 2 of 2, every stated score reproduced.\n"
                         "Zones: 4 (common 2, own 2). Forms: 12 + 4 null.\n"
                         "Validation: 2 windows of 2 steps (freq D), 2020-01-11 .. 2020-01-22.\n"
                         "Not checked on: the windows span 2020-01-11 .. 2020-01-22; no validation window has dates "
                         "in Feb, Mar, Apr, May, Jun, Jul, Aug, Sep, Oct, Nov, Dec, so events of those months are not "
                         "seen in them; the forecast itself lies after 2020-01-22. 2 of 16 forms name dates outside "
                         "the windows (by form at the end).\n")
    assert md.endswith("## Not checked on (by form)\n- trees NULL-2: 2020-02-01..2020-02-02\n"
                       "- statistical NULL-2: 2020-02-01..2020-02-02\n")
    assert "| trees (final champion) | 1.2 | yes | 1 | 1 | 6 + 2 null | accepted |" in md
    assert "| 1 | paydays | statistical 40%, trees 40% | statistical 1.5, trees 1.5 | statistical 6, trees 6 | after " \
           "payday under |" in md
    assert "| paydays | statistical: the model does not know PAYDAY, trees: the model does not know PAYDAY | " \
           "statistical: PAYDAY-F1 (A), statistical: PAYDAY-F2 (B), statistical: PAYDAY-F3 (D), trees: PAYDAY-F1" in md
    assert "| statistical, trees | statistical: PAYDAY-F3, trees: PAYDAY-F3 | no |" in md
    assert md.count("| null |") == 1 and "| trees, statistical | no | no |" in md
    sec = md[md.index("## trees (final champion)"):]
    assert "Against the seasonal naive (lag 1): model MASE 1.2\nConcentration:" in sec
    assert "- paydays: trees nuance" in sec and "| 1 | HOLIDAY | 30% | 1.5 | 6 | holiday under |" in sec
    hyp = json.loads((t / "errors/hypotheses.json").read_text())
    assert len(hyp) == 16
    pay = next(h for h in hyp if h["champion"] == "trees" and h["id"] == "PAYDAY-F1")
    assert (pay["champions"], pay["common_error"]) == (["statistical", "trees"], "paydays")
    assert (t / "errors/trees/pool.csv").read_text() == (next(t.glob(".autohelix/runs/*-trees")) / (
        "iterations/002/observe/pipeline/output/pool.csv")).read_text()
    goal = yaml.safe_load((t / "autohelix/error-analyst-trees/config.yaml").read_text())
    assert "errors/trees/pool.csv" in goal["goal"] and goal["scope"]["editable"] == ["errors/trees/"]
    assert (t / "autohelix/error-analyst-trees/check.py").exists()
    log = cli.sh("git", "-C", t, "status", "--porcelain", "errors", "RESULT.md", capture_output=True, text=True).stdout
    assert log == ""  # committed


def test_a_champion_whose_score_does_not_reproduce_or_whose_analysis_fails_twice_is_reported(tmp_path, monkeypatch):
    t = finished(tmp_path)
    stand_ins(monkeypatch, t, broken=("statistical", "trees"))
    errors.run(t, None)
    md = (t / "errors/ERRORS.md").read_text()
    assert "Champions analysed: 0 of 2, stated score reproduced for 1 of 2." in md
    assert "Analysis skipped: stated not reproduced" in md
    assert "Analysis not accepted: zone PAYDAY: 3 form(s) of 2 kind(s)" in md
    assert json.loads((t / "errors/hypotheses.json").read_text()) == []


def test_report_runs_the_step_also_when_not_accepted_and_still_fails(tmp_path, monkeypatch):
    t = make_task(tmp_path / "t", {"statistical": ("AutoTheta", 1.9)}, {}, {"seasonal_naive": 1.68})
    ran = []
    monkeypatch.setattr(errors, "run", lambda t_, env, parallel=False: ran.append((t_, parallel)))
    monkeypatch.setattr(cli, "ensure_env", lambda: None)
    with pytest.raises(cli.NotAccepted):
        cli.cmd_report(argparse.Namespace(dir=str(t), foreground=True, one_by_one=False))
    assert ran == [(t, True)]  # the analysts run all at once unless --one-by-one


def test_the_analysts_run_all_at_once_by_default_and_one_by_one_on_request(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "autohelix_run", lambda t_, env, config, a, **k: seen.append(threading.get_ident())
                        or time.sleep(0.2))
    monkeypatch.setattr(cli, "merge_run", lambda *a: None)
    configs = ["a", "b", "c"]
    for parallel, threads in ((True, 3), (False, 1)):
        seen.clear()
        errors.run_agents(tmp_path, None, configs, dict.fromkeys(configs, "error-analyst"), parallel)
        assert len(set(seen)) == threads


def test_a_blend_champion_reads_the_forecasts_its_script_wrote_like_any_other(tmp_path, monkeypatch):
    t = finished(tmp_path)
    add_pool(t, honest=1.0, in_sample=0.9)
    assert errors.blend_pool(t, {"recipe": t / "recipes/pool.yaml"}) == ("pool.py", None)  # an older task: none yet
    pool(t / "pool/pool.pool.csv", level=3.0)  # kit/pool.py writes the blend's forecasts beside pool.json
    ens = next(c for c in errors.champions(t) if c["name"] == "ensemble")
    assert (ens["pool"], ens["score"], ens["blend_script"]) == (t / "pool/pool.pool.csv", 0.9, "pool.py")
    assert errors.blend_pool(t, {"recipe": t / "recipes/dwabi_tsf.yaml"}) == ("dwabi_tsf.py", None)
    assert errors.blend_pool(t, {"recipe": t / "recipes/trees.yaml"}) == (None, None)


def test_an_older_blend_gets_its_file_from_its_scripts_or_stops(tmp_path, monkeypatch):
    t = finished(tmp_path)
    add_pool(t, honest=1.0, in_sample=0.9)
    cli.commit(t, "pool", "pool", "recipes")
    ran = []

    def scripts(t_, env, same=True):  # kit/pool.py and kit/dwabi_tsf.py again: no model runs, only saved forecasts
        ran.append(t_)
        pool(t_ / "pool/pool.pool.csv", level=3.0)
        (t_ / "pool/members/m1.yaml").unlink()  # a file today's scripts no longer write: put back
        (t_ / "recipes/dwabi_tsf.yaml").write_text("blend: []\n")  # a blend this task did not train: not kept
        pool(t_ / "pool/dwabi_tsf.pool.csv", level=3.0)
        if not same:
            (t_ / "pool/pool.json").write_text("{}")

    monkeypatch.setattr(errors, "rerun_blends", scripts)
    c = {"name": "ensemble", "pool": None, "blend_script": "pool.py"}
    assert errors.blend_file(t, None, c) == t / "pool/pool.pool.csv" and ran == [t]
    assert (t / "pool/members/m1.yaml").exists()
    assert not (t / "recipes/dwabi_tsf.yaml").exists() and not (t / "pool/dwabi_tsf.pool.csv").exists()
    (t / "pool/pool.pool.csv").unlink()
    monkeypatch.setattr(errors, "rerun_blends", lambda t_, env: scripts(t_, env, same=False))
    why = errors.blend_file(t, None, c)
    assert isinstance(why, str) and "another blend" in why
    assert not (t / "pool/pool.pool.csv").exists()  # put back as it was
    assert json.loads((t / "pool/pool.json").read_text())["honest_score"] == 1.0

