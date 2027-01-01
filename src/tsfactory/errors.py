"""The error-analysis step (`tsf errors DIR`; also at the end of `tsf report` and `tsf batch`): where each champion of
a finished task errs, and hypotheses about what it lacks, in errors/ERRORS.md and errors/hypotheses.json.

1. Champions: each family's result, the free branches' best accepted steps, the ensemble branch's result and the final
   champion (champion/score.json), without repeats; settings.yaml `error_analysis: {champions: ...}` narrows them.
2. Each champion's own forecasts on the validation windows (its pool.csv, kit/pool.py's members; never the task's
   output/pool.csv, which holds the last validated recipe; a blend of tsf train's: pool/pool.pool.csv or
   pool/dwabi_tsf.pool.csv, which kit/pool.py and kit/dwabi_tsf.py write; a task trained before they did: those
   scripts once more, kept only if the blend comes out the same). A champion without one (a baseline) is validated
   once (kit/validate.py).
3. The skill's deterministic report (forecast-error-analysis, pinned in FEA_VERSION) on it, with the history and the
   champion's stated score: a score that does not reproduce stops that champion's analysis.
4. One analyst agent per champion (an AutoHelix run, autohelix/error-analyst-<champion>/; settings.yaml agents role
   error-analyst), all at once: it writes errors/<champion>/ (ANALYSIS.md, zones.csv, forms.json).
5. A check by code (errors_check.py) after its turn; failed, the agent gets the check's text and one more turn; failed
   again, the analysis is not accepted (the step goes on).
6. A summary agent (autohelix/error-summary/, role error-summary) arranges the accepted zones into errors shared by
   champions and their own (errors/summary.json); 7. checked by code the same way. ERRORS.md and hypotheses.json are
   built by code from it and the analysts' files: every number is copied, none computed by an agent.
Then one line in RESULT.md points to errors/ERRORS.md, and errors/ is committed."""
import argparse
import contextlib
import csv
import datetime
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from tsfactory import cli
from tsfactory import errors_check as check
from tsfactory.recipe import settings as task_settings

PIN = cli.PKG / "FEA_VERSION"
SKILL_IN_REPO = "skills/forecast-error-analysis"  # the skill's folder in its repository
BRIEF_IN_REPO, BRIEF = "docs/stage/ANALYST.md", "ANALYST.md"  # the analyst's brief there; beside SKILL.md here
SKILL_IN_TASK = f"{cli.KIT}/forecast-error-analysis"  # where the agents read it (their sandbox reads only the task)
ANALYST, SUMMARY = "error-analyst", "error-summary"  # settings.yaml agents roles
LINE_START = "Error analysis:"  # RESULT.md's line of this step: the result, or running, or failed
RESULT_LINE = f"{LINE_START} errors/ERRORS.md"
HISTORY = "errors/history_long.csv"  # data/history.csv in the pool's long form (id, target, timestamp, actual)


# ---- the skill, pinned


def pin() -> tuple:
    """(tag, the commit it names, repository URL) from FEA_VERSION's first two lines."""
    lines = PIN.read_text().splitlines()
    tag, sha = lines[0].split()
    return tag, sha, lines[1].strip()


def skill_dir(repo: str | None = None, root: Path | None = None) -> Path:
    """The pinned skill's folder in the tsfactory cache (SKILL.md, scripts/, ...; its stage brief as ANALYST.md),
    fetched once by git at exactly the pinned commit (git checks every object against its hash)."""
    tag, sha, url = pin()
    root = root or cli.cache_root()
    d = root / "skills" / f"forecast-error-analysis-{tag}-{sha[:12]}"  # a new commit under the same tag: fetched anew
    if (d / "SKILL.md").exists() and (d / BRIEF).exists():
        return d
    d.parent.mkdir(parents=True, exist_ok=True)
    with open(d.parent / f"{d.name}.lock", "w") as lk:  # two tsf commands at once: the second waits, then reuses
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not ((d / "SKILL.md").exists() and (d / BRIEF).exists()):
            fetch(repo or url, sha, d)
    return d


def fetch(repo: str, sha: str, d: Path):
    with tempfile.TemporaryDirectory() as tmp:
        # http.lowSpeed*: a stalled network (under 1 byte/s for two minutes) fails with the message below instead of
        # hanging `tsf setup`; a working one sends this ~1 MB repository in seconds
        git = [*cli.GIT, "-c", "http.lowSpeedLimit=1", "-c", "http.lowSpeedTime=120", "-C", tmp]
        steps = (["init", "-q"], ["fetch", "-q", "--depth", "1", repo, sha], ["checkout", "-q", "FETCH_HEAD"])
        for step in steps:
            r = subprocess.run(git + step, capture_output=True, text=True, check=False)
            if r.returncode:
                raise cli.Failed(f"the error-analysis skill could not be fetched from {repo} at {sha} (is the network "
                                 f"up, is the host reachable?): git {step[0]}: {r.stderr.strip()}")
        got = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        src, brief = Path(tmp) / SKILL_IN_REPO, Path(tmp) / BRIEF_IN_REPO
        if got != sha or not (src / "SKILL.md").exists() or not brief.exists():
            raise cli.Failed(f"{repo} at {sha} has no {SKILL_IN_REPO}/SKILL.md or {BRIEF_IN_REPO}: not installed")
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(src, d, ignore=shutil.ignore_patterns("__pycache__", ".git"))
        shutil.copy(brief, d / BRIEF)


# ---- which champions


def settings_champions(t: Path):
    """settings.yaml error_analysis: None (switched off), "all", or a list of champion names; anything else is refused
    before any work. Accepted: false/true, {champions: all | false | true | a name | [names]}, a name or [names]."""
    ea = task_settings.load(t).get("error_analysis", {"champions": "all"})
    ch = ea.get("champions", "all") if isinstance(ea, dict) else ea
    if ch is False or ch is None and not isinstance(ea, dict):
        return None
    if ch is True or ch in (None, "all"):
        return "all"
    if isinstance(ch, str):
        return [ch]
    if isinstance(ch, list) and ch and all(isinstance(x, str) for x in ch):
        return ch
    raise cli.Failed(f"settings.yaml error_analysis: {ea!r} is not understood; write false, "
                     "{champions: all}, or {champions: [names]} such as [ensemble, trees]")


def own_pool(results) -> Path | None:
    """A result's own pool.csv beside its valid_results.json: an iteration's observe/pipeline/output/, or a zero-run
    model's runs/<model>.pool.csv beside runs/<model>.json."""
    if not results:
        return None
    r = Path(results)
    p = r.parent / "pool.csv" if r.name == "valid_results.json" else r.with_name(r.stem + ".pool.csv")
    return p if p.exists() else None


def code_of(t: Path, r: dict) -> dict:
    """How to validate the result again (kit/validate.py's RECIPE or FORECAST), and its code in words."""
    if r.get("folder"):
        rel = Path(r["folder"]).relative_to(t)
        return {"FORECAST": f"{rel}/forecast.py", "code": f"its folder {rel}/ (forecast.py)"}
    if r.get("script"):
        return {"FORECAST": r["script"], "code": r["script"]}
    rel = Path(r["recipe"]).relative_to(t)
    return {"RECIPE": str(rel), "code": f"its recipe {rel} (run by kit/forecast.py; kit/MENU.md explains it)"}


BLENDS = {"pool.yaml": ("pool.py", "pool.pool.csv"), "dwabi_tsf.yaml": ("dwabi_tsf.py", "dwabi_tsf.pool.csv")}


def blend_pool(t: Path, r: dict):
    """(the script that writes it, its pool.csv or None) of a blend of tsf train's (recipes/pool.yaml, kit/pool.py;
    recipes/dwabi_tsf.yaml, kit/dwabi_tsf.py: the ensemble branch's start); (None, None) for any other result."""
    rec = Path(r["recipe"]) if r.get("recipe") else None
    if rec is None or rec.parent != t / "recipes" or rec.name not in BLENDS:
        return None, None
    script, name = BLENDS[rec.name]
    return script, (t / "pool" / name if (t / "pool" / name).exists() else None)


def final_row(t: Path, rows: list):
    """The final champion (champion/score.json) as a row: one of `rows` by its family and source (not by its text), or
    the bar it fell back to. One whose score is not the row's any more (trained again after the report) is refused."""
    try:
        s = json.loads((t / "champion/score.json").read_text())
    except (OSError, ValueError):
        return None
    if mine := next((r for r in rows if (r["family"], r.get("source")) == (s.get("family"), s.get("source"))), None):
        if round(float(mine.get("in_sample", mine["score"])), 6) != round(float(s["valid_score"]), 6):
            raise cli.Failed(f"champion/ ({s['family']} {s['valid_score']}) is older than the results "
                             f"({mine['family']} {mine.get('in_sample', mine['score'])}): run `tsf report` again first")
        return mine
    if s.get("source") == "custom":
        if (cr := cli.custom_row(t)) is None:
            raise cli.Failed("champion/ is the custom baseline, but its results are gone (custom_baseline/forecast.py "
                             "or zero/custom_baseline/): run `tsf report` again first")
        return {**cr, "family": "custom-baseline"}
    if s.get("source") == "simple baseline":
        return {"family": "simple-baseline", "score": s["valid_score"], "where": s["from"], "results": None,
                "script": s.get("script") or "champion/forecast.py"}
    return None


def champions(t: Path, names="all") -> list:
    """Per champion: name, where it comes from, the score to reproduce, its pool.csv (None: to validate) and code."""
    rows = [r for r in cli.families(t) + cli.free_rows(t) + [x for x in [cli.ensemble_row(t)] if x]
            if r["score"] is not None]
    fin = final_row(t, rows)
    if fin is not None and fin not in rows:
        rows.append(fin)
    if names != "all" and (unknown := [n for n in names if n not in {r["family"] for r in rows}]):
        raise cli.Failed(f"settings.yaml error_analysis names {', '.join(unknown)}, which is no champion of this task "
                         f"(its champions: {', '.join(sorted({r['family'] for r in rows}))})")
    out, seen = [], {}
    for r in rows:
        script, blended = blend_pool(t, r)
        pool = own_pool(r.get("results")) or blended
        key = hashlib.sha256(pool.read_bytes()).hexdigest() if pool else r["where"]
        if names != "all" and r["family"] not in names:
            continue
        if key in seen:  # the same forecasts as an earlier champion: one analysis, which is the final one if it is
            seen[key]["final"] = seen[key]["final"] or r is fin
            continue
        c = {"name": r["family"], "where": r["where"], "score": r.get("in_sample", r["score"]), "final": r is fin,
             "held_out": r["score"] if "in_sample" in r else None,  # a blend: its leave-one-window-out score
             "pool": pool, "blend_script": script, **code_of(t, r)}
        out.append(c)
        seen[key] = c
    return out


# ---- the deterministic part


def long_history(t: Path, meta: dict, out: Path):
    """data/history.csv as (id, target, timestamp, actual), the pool's columns (kit/pool.py KEYS): its series are
    (id, target)."""
    with open(t / "data/history.csv", newline="") as f, open(out, "w", newline="") as g:
        w = csv.writer(g)
        w.writerow(["id", "target", "timestamp", "actual"])
        for row in csv.DictReader(f):
            for c in meta["target_columns"]:
                w.writerow([row[meta["id_column"]], c, row[meta["timestamp_column"]], row[c]])


def rerun_blends(t: Path, env: Path):
    """kit/pool.py, then kit/dwabi_tsf.py (as tsf train runs them), today's versions: they run no model, only blend the
    saved forecasts, and now also write each blend's pool.csv."""
    for script in ("pool.py", "dwabi_tsf.py"):
        cli.sh("python", cli.RECIPE / script, cwd=t, env=cli.in_env(env))


def blend_file(t: Path, env: Path, c: dict):
    """The pool.csv of a blend from a task trained before kit/pool.py wrote it: its scripts once more, kept only if
    every file they wrote before comes out the same (the same blend); pool/ and recipes/ are then as trained, plus
    the pool.csv of each blend the task has (else all put back). The path, or why not."""
    name = c["blend_script"]
    paths = ["pool", "recipes"]

    def status():
        return subprocess.run(cli.GIT + ["-C", str(t), "status", "--porcelain", "--", *paths], capture_output=True,
                              text=True, check=True).stdout.splitlines()

    def tracked(p):
        return subprocess.run(cli.GIT + ["-C", str(t), "ls-files", "--error-unmatch", p], capture_output=True,
                              check=False).returncode == 0

    if status():
        return f"pool/ or recipes/ has uncommitted changes; kit/{name} not run again"
    try:
        rerun_blends(t, env)
    except cli.Failed as e:
        changed = [f"the scripts failed: {e}"]
    else:
        changed = [x[3:] for x in status() if "M" in x[:2]]  # deleted: an older script's file today's do not write
    subprocess.run(cli.GIT + ["-C", str(t), "checkout", "--", *paths], check=True)  # back as trained
    keep = [] if changed else [f"pool/{f}" for r, (_, f) in BLENDS.items() if tracked(f"recipes/{r}")]
    subprocess.run(cli.GIT + ["-C", str(t), "clean", "-fdq", *[x for k in keep for x in ("-e", k)], "--", *paths],
                   check=True)  # what it just wrote, but the trained blends' pool.csv (a blend it did not train: gone)
    if changed:
        return (f"kit/{name} run again does not give the blend that was trained ({', '.join(changed)}); "
                "pool/ and recipes/ put back")
    c["kept"] = [k for k in keep if (t / k).exists()]  # committed with the analysis (nothing else of pool/)
    p = blend_pool(t, {"recipe": t / "recipes" / next(k for k, v in BLENDS.items() if v[0] == name)})[1]
    return p or f"kit/{name} run again wrote no forecasts of the blend"


def validated_pool(t: Path, env: Path, c: dict) -> Path:
    """kit/validate.py once on a champion that has no pool.csv of its own and is no blend (a simple baseline, a
    custom baseline without one)."""
    print(f"errors: {c['name']} has no forecasts of its own on the validation windows; validating it once", flush=True)
    cli.sh("python", f"{cli.KIT}/validate.py", cwd=t, env={
        **cli.in_env(env), "RECIPE": c.get("RECIPE", ""), **({"FORECAST": c["FORECAST"]} if "FORECAST" in c else {}),
        "AUTOHELIX_CALL": "tsf-errors", "AUTOHELIX_PREVIOUS": "/nonexistent"})
    return t / "output/pool.csv"


def factory_score(t: Path, env: Path, pool: Path):
    """The score of pool.csv by the factory's own code (errors_score.py: this tsfactory's kit/pool.py and metrics.py,
    validate.py's averaging over series and windows with its window weights), or why it cannot be computed. Not the
    task's kit copy: a task trained by an older tsfactory has an older pool.py (no Pool.mean)."""
    r = subprocess.run(["python", "-I", str(Path(__file__).with_name("errors_score.py")), str(cli.RECIPE), str(pool)],
                       cwd=t,
                       env=cli.in_env(env), capture_output=True, text=True, check=False)
    if r.returncode:
        return (r.stderr or r.stdout).strip().splitlines()[-1:] or ["errors_score.py failed"]
    return float(r.stdout)


def skill_metrics(env: Path, skill: Path) -> set:
    """The metrics the pinned skill's report recomputes: the choices of its --stated-metric, read from its own
    command line (its --help), so that a newer skill's list is used as it is."""
    r = subprocess.run([*(["python"] if env else [sys.executable]), "-I", str(skill / "scripts/fea_report.py"), "--help"],
                       env=cli.in_env(env) if env else None, capture_output=True, text=True, check=False)
    m = re.search(r"--stated-metric \{([^}]*)\}", r.stdout)
    return set(m.group(1).split(",")) if m else set()


def champion_pool(t: Path, env: Path, c: dict, out: Path) -> str:
    """The champion's own pool.csv copied to `out`; '' or why there is none (this champion only: the others go on)."""
    try:
        src = c["pool"]
        if src is None and c.get("blend_script"):
            src = blend_file(t, env, c)
            if isinstance(src, str):
                return src
        shutil.copy(src or validated_pool(t, env, c), out)
    except cli.Failed as e:
        return str(e)
    return ""


def fea(t: Path, env: Path, c: dict, ctx: dict) -> dict:
    """errors/<champion>/pool.csv and fea/ (the skill's report); the champion's status: reproduced or why not. The score
    is checked by the factory's own code at the precision it is stated in (6 decimals: validate.py and kit/pool.py
    round to them); then the skill's own check, where it can recompute the task metric on unweighted windows."""
    d = t / "errors" / c["name"]
    d.mkdir(parents=True)
    if why := champion_pool(t, env, c, d / "pool.csv"):
        return {"reproduced": False, "why": f"no forecasts to analyse: {why}"}
    metric = ctx["metric"]
    got = factory_score(t, env, d / "pool.csv")
    if isinstance(got, list):
        return {"reproduced": False, "why": f"its score cannot be recomputed from its pool.csv: {got[0]}"}
    if round(got, 6) != round(float(c["score"]), 6):
        return {"reproduced": False, "why": f"stated {metric} {c['score']}, its pool.csv gives {round(got, 6)}"}
    weighted = "window_weight" in (d / "pool.csv").open().readline().strip().split(",")
    if "skill_metrics" not in ctx:
        ctx["skill_metrics"] = skill_metrics(env, ctx["skill"])
    skill_checks = metric.lower() in ctx["skill_metrics"] and not weighted  # else its check cannot reproduce a correct score
    cmd = ["python", "-I", ctx["skill"] / "scripts/fea_report.py", d / "pool.csv", "--out", d / "fea", "--series",
           "id", "target", "--history", ctx["history"], "--history-date", "timestamp", "--history-value", "actual",
           "--quiet"]
    cmd += ["--stated-score", f"{float(c['score']):.6f}", "--stated-metric", metric.lower()] if skill_checks else []
    with open(d / "fea.log", "w") as log:  # the skill's output, kept beside its report
        r = subprocess.run([str(x) for x in cmd], cwd=t, env=cli.in_env(env), stdout=log, stderr=subprocess.STDOUT,
                           check=False)
    if r.returncode or not (d / "fea/report.json").exists():
        return {"reproduced": False, "why": f"the skill's report failed (errors/{c['name']}/fea.log)"}
    sc = json.loads((d / "fea/report.json").read_text())["info"].get("score_check") or {}
    if skill_checks and not sc.get("reproduced"):
        near = (sc.get("closest") or {}).get("value")
        return {"reproduced": False, "why": f"the factory's code reproduces {metric} {c['score']} from its pool.csv, "
                                            f"the skill's report does not (closest {near}; errors/{c['name']}/fea/report.md)"}
    return {"reproduced": True, "why": ""}


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def period(freq: str) -> tuple:
    """What one timestamp of a pandas frequency alias stands for: ("months", n, starts) for month, quarter and year
    frequencies (stamped at the period's start: MS, QS, YS; else at its end), ("days", n) for weeks (stamped at the
    week's end, as W-SUN), ("days", 1) for a day and anything finer (the timestamp's own date)."""
    base = freq.lstrip("0123456789").split("-")[0]
    mult = int(freq[:len(freq) - len(freq.lstrip("0123456789"))] or 1)
    for prefixes, months in ((("Y", "A", "BY", "BA"), 12), (("Q", "BQ"), 3), (("M", "BM"), 1)):
        if base.startswith(prefixes) and not base.startswith("MIN"):  # "min" is minutes
            return "months", months * mult, base.endswith("S")
    return ("days", 7 * mult) if base.startswith("W") else ("days", 1)


def covered_months(stamps: set, freq: str) -> set:
    """The calendar months (1-12) that the periods of these timestamps (YYYY-MM-DD...) cover."""
    kind, n, *starts = period(freq)
    out = set()
    for ts in stamps:
        d = datetime.date.fromisoformat(ts[:10])
        if kind == "months":
            first = d.month - 1 if starts[0] else d.month - n  # 0-based month index of the period's first month
            out |= {(first + k) % 12 + 1 for k in range(n)}
        else:
            out |= {(d - datetime.timedelta(days=k)).month for k in range(n)}
    return out


def windows(pool: Path, freq: str) -> dict:
    """The validation windows from a pool.csv: their count, first and last date, and the calendar months that no
    window's periods cover (by the data's frequency)."""
    cuts, stamps = set(), set()
    with open(pool, newline="") as f:
        for row in csv.DictReader(f):
            cuts.add(row["cut"])
            stamps.add(row["timestamp"])
    have = covered_months(stamps, freq)
    return {"n": len(cuts), "first": min(stamps)[:10], "last": max(stamps)[:10], "cuts": sorted(x[:10] for x in cuts),
            "missing_months": [MONTHS[m - 1] for m in range(1, 13) if m not in have]}


def windows_text(w: dict, meta: dict) -> tuple:
    """(the windows in one line, what they do not cover)."""
    line = f"{w['n']} windows of {meta['horizon']} steps (freq {meta['freq']}), {w['first']} .. {w['last']}"
    gap = (f"no validation window covers {', '.join(w['missing_months'])}, so events of those months are not "
           "seen in them" if w["missing_months"] else "every calendar month is covered by some window, but each "
                                                       "yearly event is seen in a few windows at most")
    return line, (f"the windows span {w['first']} .. {w['last']}; {gap}; the forecast itself lies after "
                  f"{meta['history_end']}.")


# ---- the agents


def agent_block(t: Path, others=None) -> dict:
    """The agent CLI and turn limit of the task's prep agent; for Claude Code its sandbox as `tsf init` writes it, for
    the task where it is now (a copied task's configs name the folder it was made in), and no scoring tool. An analyst
    (others: the other champions' names; the summary agent: none) runs no model (TSF_ANALYST: every script of
    model_code refuses to start) and reads no other champion's folder (errors/<other>/ in any copy of the task: its
    shell's sandbox and its file tools refuse) nor git."""
    ag = yaml.safe_load((t / "autohelix/prep/config.yaml").read_text())["agent"]
    s = cli.sandbox_settings(t)
    if others is not None:
        hidden = [f"{cli.copies(t)}/**/errors/{o}" for o in others] + [f"{cli.copies(t)}/**/.git"]  # git show: too
        s["sandbox"]["filesystem"]["denyRead"] += hidden
        s["permissions"]["deny"] += [f"Read(/{h}/**)" for h in hidden]  # `//`: absolute in permission rules
        s["env"] = {**s.get("env", {}), "TSF_ANALYST": "1"}
    args = ["--settings", json.dumps(s), "--strict-mcp-config"]
    return {"agent": ag["cli"], "agent_timeout": str(ag["timeout"]),
            "extra_args": f"  extra_args: {json.dumps(args)}\n" if ag["cli"] == "claude-code" else ""}


GUARDED = ("forecast.py", "forecast_new.py", "validate.py", "zero_run.py")  # the kit scripts that run models
ANCHOR = "from pathlib import Path\n"  # where each of them has the guard (every version since it was written)


def model_code(t: Path) -> list:
    """Every script of the task that runs a model, as a path in it: the kit's, each free branch's own forecast.py,
    the custom baseline's and the champion's copy (whichever exist). The analysts and the summary agent run none."""
    return [f"{cli.KIT}/{n}" for n in GUARDED] + [f"{d}/forecast.py" for d in (*cli.FREE.values(), cli.CUSTOM,
                                                                                   "champion")]


def guard_block(name: str) -> str:
    """The analyst's guard for a task's kit script made before it had one (self-contained: its own imports)."""
    return (f"\nimport os as _tsf_os  # tsf errors: the error analysts run no model (put back after the analysis)\n"
            f"import sys as _tsf_sys\n\nif _tsf_os.environ.get(\"TSF_ANALYST\"):\n"
            f"    _tsf_sys.exit(\"{name} does not run in the error analysis: it runs no model. Read the champion's "
            f"forecasts (errors/<champion>/pool.csv) and the skill's report (errors/<champion>/fea/) instead.\")\n")


def guarded(text: str, name: str) -> str:
    """`text` with the guard: as it is if it has one; else the block after ANCHOR (none: at the top), nothing else
    changed (checked: the block taken out gives `text` back)."""
    if "TSF_ANALYST" in text:
        return text
    i = text.find(ANCHOR)
    i = i + len(ANCHOR) if i >= 0 else after_future(text)
    out = text[:i] + guard_block(name) + text[i:]
    if out.replace(guard_block(name), "", 1) != text:
        raise cli.Failed(f"{name}: the analyst's guard would change more than itself")
    try:
        compile(out, name, "exec")
    except SyntaxError as e:
        raise cli.Failed(f"{name}: the analyst's guard cannot go in it ({e})") from None
    return out


def after_future(text: str) -> int:
    """Where code may go first in a script: after its last `from __future__` import (none: its top, after a #! line)."""
    lines = text.splitlines(keepends=True)
    n = max((k + 1 for k, x in enumerate(lines) if x.startswith("from __future__ ")), default=0)
    n = n or int(bool(lines) and lines[0].startswith("#!"))
    return sum(len(x) for x in lines[:n])


def guard_code(t: Path) -> dict:
    """The task's scripts that run a model (model_code) and lack the guard, guarded for the analysis; their bytes
    before it (to put back), by path in the task."""
    was = {}
    for rel in model_code(t):
        p = t / rel
        if p.exists() and (g := guarded(text := p.read_text(), rel)) != text:
            was[rel] = p.read_bytes()
            p.write_text(g)
    return was


def unguard_code(t: Path, was: dict):
    for rel, b in was.items():
        (t / rel).write_bytes(b)


PLACEHOLDERS = ("<STAGE_DIR>", "<HISTORY_END>", "<CHAMPION_DESCRIPTION>", "<N_WINDOWS>", "<HORIZON>", "<CUTS>",
                "<BUDGET>", "<WHAT_THE_WINDOWS_DO_NOT_COVER>")  # what the skill's ANALYST.md leaves to the stage


def brief(t: Path, c: dict, ctx: dict) -> str:
    """The skill's own analyst brief (ANALYST.md of the pinned version) with its placeholders filled for this champion,
    indented for the config's goal. A placeholder the factory does not know (a newer brief) stops the step."""
    text = (t / SKILL_IN_TASK / BRIEF).read_text()
    meta, w = ctx["meta"], ctx["w"]
    fill = dict(zip(PLACEHOLDERS, ("this task folder", meta["history_end"], c["code"], str(w["n"]),
                                   str(meta["horizon"]), ", ".join(w["cuts"]),
                                   "as many as the zones need (no budget is set here)", ctx["not_covered"])))
    for k, v in fill.items():
        text = text.replace(k, v)
    if left := sorted(set(re.findall(r"<[A-Z][A-Z_]+>", text)) - {"<ZONE>"}):  # <ZONE>: the form ids' pattern
        raise cli.Failed(f"the skill's {BRIEF} has placeholders the factory does not fill: {', '.join(left)}")
    return "\n".join(f"  {x}" if x else "" for x in text.splitlines())


def write_config(t: Path, config: str, tmpl: str, others=None, text="", **values):
    """autohelix/CONFIG/config.yaml, final: its agent's model and effort from settings.yaml for ROLE set here (the
    runs start all at once; one that still wrote and committed its config would move the others' checkout)."""
    role = values.pop("role")
    d = t / "autohelix" / config
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    out = cli.render(cli.RECIPE / tmpl, **values, **agent_block(t, others))
    (d / "config.yaml").write_text(out.replace("{brief}", text))  # last: the brief's own braces stay as they are
    shutil.copy(Path(check.__file__), d / "check.py")  # $AUTOHELIX_EXPERIMENT/check.py
    cli.set_agent(t, config, role)


GIT_LOCK = threading.Lock()  # held by whoever commits to the task while the agents run (and by a stop: restore)
STOPPING = threading.Event()  # set by a stop: no agent's run starts after it


class Stopped(Exception):
    """A run that was to start after a stop."""


class StartLock:
    """GIT_LOCK as cli.autohelix_run takes it to start a run: refused once a stop began (halt), so a worker cannot
    start the next analyst while the stop kills the last one's run."""

    def __enter__(self):
        if STOPPING.is_set():
            raise Stopped
        GIT_LOCK.acquire()
        if STOPPING.is_set():
            GIT_LOCK.release()
            raise Stopped

    def __exit__(self, *exc):
        GIT_LOCK.release()


def halt():
    """A stop's first move: no agent's run starts from now on (StartLock refuses)."""
    STOPPING.set()


def run_agents(t: Path, env: Path, configs: list, roles: dict, parallel=False) -> dict:
    """One AutoHelix run per config (2 iterations: the work, and one retry with the check's text; it stops once the
    check passes), landing manually and merged when it ends, as the branches are (cli.branches): one at a time, or all
    at once with --parallel (the flag of tsf train)."""
    if not configs:  # no champion reproduced: nothing to run
        return {}
    a = argparse.Namespace(command="errors", iterations=2, time=None, cost=None)

    def one(config):
        run = {}
        log = t / ".tsf" / f"{config}.log"
        with open(log, "w") as lg:
            code = cli.autohelix_run(t, env, config, a, land_manual=True, log=lg, lock=StartLock(), run=run,
                                     role=roles[config], no_report=True)
        with GIT_LOCK:
            merged = cli.merge_run(t, config, run.get("dir"))
        return " and ".join(x for x in (f"its run ended with exit {code}" if code else "",
                                        "its files could not be merged" if merged else "") if x)

    (t / ".tsf").mkdir(exist_ok=True)
    with ThreadPoolExecutor(len(configs) if parallel else 1) as ex:
        return {c: f"{why} (.tsf/{c}.log)" for c, why in zip(configs, ex.map(one, configs)) if why}


# ---- ERRORS.md and hypotheses.json


def pct(v) -> str:
    return f"{float(v):.0%}"


def cell(v) -> str:
    """An agent's text as one Markdown table cell (or list line): no line breaks, no column bars."""
    return " ".join(str(v).split()).replace("|", "\\|")


def per(items: list, key: str, fmt=str, sep=" ") -> str:
    """'ensemble 29%, trees 31%' for (champion, zone row) pairs; the bare value when there is one."""
    vals = [(ch, cell(fmt(z.get(key, "")))) for ch, z in items]
    return vals[0][1] if len(vals) == 1 else ", ".join(f"{ch}{sep}{v}" for ch, v in vals)


def forms_cell(fs: list, multi: bool) -> tuple:
    """(forms (kind), external data, oracle) cells for (champion, form) pairs."""
    def name(ch, f):
        return (f"{ch}: " if multi else "") + cell(f["id"])
    lab = [f"{name(ch, f)} ({f['kind']})" for ch, f in fs]
    ext = [name(ch, f) for ch, f in fs if f.get("external_data")]
    orc = [name(ch, f) for ch, f in fs if f.get("oracle")]
    return ", ".join(lab), ", ".join(ext) or "no", ", ".join(orc) or "no"


def zone_tables(groups: list, data: dict) -> list:
    """The errors table and the hypotheses table of a list of (name, seen, [(champion, zone)]) groups."""
    err = ["| # | zone | share of error per champion | lift | windows | what is seen |", "|---|---|---|---|---|---|"]
    hyp = ["| zone | the model does not know | forms (kind) | champions | external data | oracle |",
           "|---|---|---|---|---|---|"]
    for i, (name, seen, members) in enumerate(groups, 1):
        zs = [(ch, data[ch]["zones"][z]) for ch, z in members]
        err.append(f"| {i} | {cell(name)} | {per(zs, 'share_scaled_err', pct)} | {per(zs, 'lift')} | "
                   f"{per(zs, 'n_windows')} | {cell(seen)} |")
        fs = [(ch, f) for ch, z in members for f in data[ch]["forms"] if f["zone"] == z]
        chs = sorted({ch for ch, _ in members})
        cells = forms_cell(fs, len(chs) > 1)
        idea = per(zs, "idea", sep=": ")
        hyp.append(f"| {cell(name)} | {idea} | {cells[0]} | {', '.join(chs)} | {cells[1]} | {cells[2]} |")
    return err, hyp


def groups_of(summary: dict, data: dict) -> tuple:
    """(common groups, own groups per champion) as (name, seen, [(champion, zone)]), ordered by the largest share."""
    def share(members):
        return max(float(data[ch]["zones"][z]["share_scaled_err"]) for ch, z in members)
    common = [(c["name"], c.get("seen", ""), [(z["champion"], z["zone"]) for z in c["zones"]])
              for c in summary.get("common", [])]
    own = {ch: [(z["zone"], z.get("seen", ""), [(ch, z["zone"])]) for z in summary.get("own", {}).get(ch, [])]
           for ch in data}
    return sorted(common, key=lambda g: -share(g[2])), {ch: sorted(g, key=lambda x: -share(x[2]))
                                                        for ch, g in own.items()}


def fallback_summary(data: dict) -> dict:
    """Every zone under its own champion: what ERRORS.md shows when the summary was not accepted."""
    return {"common": [], "own": {ch: [{"zone": z, "seen": d["zones"][z].get("direction", "")} for z in d["zones"]]
                                   for ch, d in data.items()}}


def hypotheses(summary: dict, data: dict, rejected: dict) -> list:
    """Every form of every accepted champion, with the champions its zone's error belongs to (not_accepted: null); then
    the forms of each analysis that was not accepted (`rejected`: champion -> (forms, why)), not_accepted: why. The
    next stage decides what to do with those; they are marked so that it cannot take them for checked ones."""
    common = {(z["champion"], z["zone"]): c for c in summary.get("common", []) for z in c["zones"]}
    out = []
    for ch, d in data.items():
        for f in d["forms"]:
            c = common.get((ch, f["zone"]))
            chs = sorted({z["champion"] for z in c["zones"]}) if c else [ch]
            out.append({"champion": ch, **theirs(f), "champions": chs, "common_error": c["name"] if c else None,
                        "not_accepted": None})
    for ch, (fs, why) in rejected.items():
        out += [{"champion": ch, **theirs(f), "champions": [ch], "common_error": None, "not_accepted": why} for f in fs]
    return out


OWN_KEYS = ("champion", "champions", "common_error", "not_accepted")  # hypotheses.json's: code's, never a form's


def theirs(f: dict) -> dict:
    """A form's own fields, without the keys code writes beside them (an agent's extra `champion` moves nothing)."""
    return {k: v for k, v in f.items() if k not in OWN_KEYS}


def rejected_forms(t: Path, chs: list) -> dict:
    """champion -> (its forms.json's forms that read as forms, why its analysis was not accepted), for the analyses
    that ran and were not accepted (a file that does not read gives no forms: there is nothing to keep)."""
    out = {}
    for c in chs:
        if c["analysis"] == "not accepted":
            try:
                fs = check.forms(t / "errors" / c["name"])
            except (OSError, ValueError):
                fs = []
            fs = [f for f in fs if isinstance(f, dict) and isinstance(f.get("id"), str)] if isinstance(fs, list) else []
            out[c["name"]] = (fs, c["why"] or "not accepted")
    return out


def header(task_name: str, chs: list, data: dict, ctx: dict) -> list:
    rep = sum(c["status"]["reproduced"] for c in chs)
    nz = sum(len(d["zones"]) for d in data.values())
    common = sum(len(g[2]) for g in ctx["groups"][0])
    nf = sum(len(d["forms"]) for d in data.values())
    nn = sum(1 for d in data.values() for f in d["forms"] if f["id"] in check.NULLS)
    nco = sum(1 for d in data.values() for f in d["forms"] if f.get("not_checked_on"))
    return [f"# Error analysis: {task_name}", "",
            f"Champions analysed: {len(data)} of {len(chs)}, " + (
                "every stated score reproduced." if rep == len(chs) else f"stated score reproduced for {rep} of "
                                                                          f"{len(chs)}."),
            f"Zones: {nz} (common {common}, own {nz - common}). Forms: {nf - nn} + {nn} null.",
            f"Validation: {ctx['windows']}.",
            f"Not checked on: {ctx['not_covered']} " + (
                f"{nco} of {nf} forms name dates outside the windows (by form at the end)." if nco else
                "No form names dates outside them."),
            "Hypotheses for phase 2: errors/hypotheses.json" + (
                " (the forms of analyses not accepted are there too, marked not_accepted)" if any(
                    c.get("analysis") == "not accepted" for c in chs) else "") +
            ". Each champion's full analysis: errors/<champion>/.", ""]


def summary_table(chs: list, data: dict, ctx: dict) -> list:
    own = {ch: sum(len(g[2]) for g in gs) for ch, gs in ctx["groups"][1].items()}
    md = [f"| champion | {ctx['metric']} | score reproduced | common zones | own zones | forms | analysis |",
          "|---|---|---|---|---|---|---|"]
    for c in chs:
        d = data.get(c["name"])
        nf = [f["id"] in check.NULLS for f in d["forms"]] if d else []
        held = f" (held out {c['held_out']})" if c.get("held_out") is not None else ""
        md.append(f"| {label(c)} | {c['score']}{held} | {'yes' if c['status']['reproduced'] else 'no'} | "
                  + (f"{len(d['zones']) - own.get(c['name'], 0)} | {own.get(c['name'], 0)} | "
                     f"{nf.count(False)} + {nf.count(True)} null" if d else " |  | ") + f" | {c['analysis']} |")
    return md + [""]


def report_lines(p: Path) -> list:
    """Three facts from the skill's report.json (its fields, not its wording): against the seasonal naive, how
    concentrated the error is, the score per validation window; a fact the report lacks is left out."""
    try:
        r = json.loads(p.read_text())
    except (OSError, ValueError):
        return []
    nb, h = r.get("info", {}).get("naive_benchmark") or {}, r.get("hints", {})
    out = []
    if {"season", "mase_model", "mase_naive", "series", "series_where_model_loses"} <= set(nb):
        out.append(f"Against the seasonal naive (lag {nb['season']}): model MASE {nb['mase_model']}, naive "
                   f"{nb['mase_naive']}; the model loses to it on {nb['series_where_model_loses']} of "
                   f"{nb['series']} series.")
    if {"worst10pct_series_share_scaled", "worst10pct_dates_share_scaled"} <= set(k := h.get("concentration") or {}):
        out.append(f"Concentration: the worst 10% of series carry a share {k['worst10pct_series_share_scaled']} of "
                   f"the scaled error, the worst 10% of dates {k['worst10pct_dates_share_scaled']}.")
    if po := [x for x in h.get("per_origin") or [] if {"origin", "mase"} <= set(x)]:
        out.append("MASE per validation window: " + ", ".join(f"{x['origin']} {x['mase']}" for x in po) + ".")
    return out


def label(c: dict) -> str:
    return c["name"] + (" (final champion)" if c["final"] else "")


def champion_section(t: Path, c: dict, data: dict, ctx: dict) -> list:
    held = (f" on the windows its weights were fitted on (the score checked here); held out {c['held_out']} (each "
            "window scored with weights picked on the others, as in RESULT.md)") if c.get("held_out") is not None else ""
    md = [f"## {label(c)}", f"From the {c['where']}; {ctx['metric']} {c['score']}{held}."]
    md += report_lines(t / "errors" / c["name"] / "fea/report.json")
    if c["name"] not in data:
        return md + ["", f"Analysis {c['analysis']}: {c['why']}", ""]
    nuances = [f"- {cell(g['name'])}: {cell(z['nuance'])}" for g in ctx["summary"].get("common", []) for z in g["zones"]
               if z["champion"] == c["name"] and z.get("nuance")]
    own = ctx["groups"][1].get(c["name"], [])
    err, hyp = zone_tables(own, data)
    return md + ["", "### Nuances of common errors", *(nuances or ["(none)"]), "", "### Own errors",
                 *(err if own else ["(none)"]), "", "### Own hypotheses", *(hyp if own else ["(none)"]), ""]


def null_row(data: dict) -> list:
    """The null forms of every champion in one row (they show the noise level, never pass)."""
    fs = [(ch, f) for ch in data for f in data[ch]["forms"] if f["id"] in check.NULLS]
    chs = list(dict.fromkeys(ch for ch, _ in fs))
    return [f"| null | noise; shuffled dates | {forms_cell(fs, len(chs) > 1)[0]} | {', '.join(chs)} | no | no |"
            ] if fs else []


def render(t: Path, chs: list, data: dict, ctx: dict) -> str:
    meta = ctx["meta"]
    md = header(meta.get("task_name", t.name), chs, data, ctx) + summary_table(chs, data, ctx)
    if ctx.get("summary_problem"):
        md += [(f"The summary of the champions' errors was not accepted ({ctx['summary_problem']}): every zone is "
                "listed under its own champion."), ""]
    if data:
        err, hyp = zone_tables(ctx["groups"][0], data)
        md += ["## Common errors (all champions)", "", *err, "", "### Hypotheses for common errors", *hyp,
               *null_row(data), ""]
    for c in chs:
        md += champion_section(t, c, data, ctx)
    nco = [f"- {ch} {cell(f['id'])}: {cell(f['not_checked_on'])}" for ch, d in data.items() for f in d["forms"]
           if f.get("not_checked_on")]
    md += ["## Not checked on (by form)", *nco, ""] if nco else []
    return "\n".join(md).rstrip() + "\n"


# ---- the step


def checked(fn, *args) -> list:
    """A check's findings; a check that cannot read the agent's files is a finding too (not accepted), never a crash."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001 -- malformed agent output of any kind
        return [f"the check could not read the files: {type(e).__name__}: {e}"]


def analyse(t: Path, env: Path, chs: list, ctx: dict) -> dict:
    """The analysts of the reproduced champions; their accepted files (zones by name, forms) per champion."""
    todo = [c for c in chs if c["status"]["reproduced"]]
    for c in chs:
        c["analysis"], c["why"] = ("skipped", c["status"]["why"]) if c not in todo else ("not accepted", "")
    for c in todo:
        write_config(t, f"{ANALYST}-{c['name']}", "config.error-analyst.yaml.tmpl",
                     others=[o["name"] for o in chs if o is not c], text=brief(t, c, ctx), role=ANALYST,
                     champion=label(c),
                     where=c["where"], metric=ctx["metric"], score=str(c["score"]), name=c["name"], code=c["code"],
                     history_end=ctx["meta"]["history_end"], windows=ctx["windows"], not_covered=ctx["not_covered"])
    was = ctx["guarded"] = guard_code(t)  # refuses under the agents too (their copies come from git); put back in work
    cli.commit(t, "Error analysis: champions' forecasts, the skill's reports, the analysts' configs", "errors",
               "autohelix", SKILL_IN_TASK, *was)
    runs = run_agents(t, env, [f"{ANALYST}-{c['name']}" for c in todo], dict.fromkeys(
        (f"{ANALYST}-{c['name']}" for c in todo), ANALYST), parallel=ctx.get("parallel", False))
    data = {}
    for c in todo:
        d = t / "errors" / c["name"]
        if bad := checked(check.analysis, d):
            c["why"] = "; ".join(bad + [x for x in [runs.get(f"{ANALYST}-{c['name']}")] if x])
            continue
        c["analysis"] = "accepted"
        data[c["name"]] = {"zones": {z["zone"].strip(): z for z in check.zones(d)},
                           "forms": [{**f, "zone": check.zone_of(f)} for f in check.forms(d)]}
    return data


def summarise(t: Path, env: Path, data: dict) -> tuple:
    """(summary, the reason it was not accepted or ''): the summary agent's errors/summary.json, checked."""
    names = sorted(data)
    write_config(t, SUMMARY, "config.error-summary.yaml.tmpl", role=SUMMARY, others=[], champions=", ".join(names),
                 names=" ".join(names))
    cli.commit(t, "Error analysis: the summary agent's config", "autohelix")
    runs = run_agents(t, env, [SUMMARY], {SUMMARY: SUMMARY})
    if bad := checked(check.summary, t / "errors", names):
        return fallback_summary(data), "; ".join(bad + list(runs.values()))
    s = json.loads((t / "errors/summary.json").read_text())
    return {"common": [{**c, "zones": [{**z, "zone": check.zone_of(z)} for z in c["zones"]]} for c in s["common"]],
            "own": {ch: [{**z, "zone": check.zone_of(z)} for z in zs or []] for ch, zs in s["own"].items()}}, ""


def add_result_line(t: Path, state: str = ""):
    """RESULT.md as `tsf report` wrote it, byte for byte, then one line: the analysis, or its `state` (running,
    failed); a later call replaces the line it added itself (the last one, and only that)."""
    res = t / "RESULT.md"
    if not res.exists():
        return
    with open(res, newline="") as f:
        text = f.read()
    if (i := text.rfind(f"\n{LINE_START}")) >= 0 and "\n" not in text[i + 1:-1]:  # our own line, the last one
        text = text[:i + 1]
    text += "" if text.endswith("\n") or not text else "\n"
    line = f"{LINE_START} {state}" if state else (f"{RESULT_LINE} (where each champion errs and what it may lack; "
                                                  "hypotheses: errors/hypotheses.json).")
    with open(res, "w", newline="") as f:
        f.write(f"{text}{line}\n")


def context(t: Path, chs: list) -> dict:
    meta = json.loads((t / "data/task.json").read_text())
    pools = [p for c in chs if (p := t / "errors" / c["name"] / "pool.csv").exists()]
    if not pools:
        raise cli.Failed(f"{t}: no champion has forecasts to analyse (see above)")
    w = windows(pools[0], meta["freq"])
    line, gap = windows_text(w, meta)
    return {"meta": meta, "metric": meta.get("metric") or "MASE", "windows": line, "not_covered": gap, "w": w}


def plan(t: Path):
    """The champions to analyse, or None when settings.yaml switches the step off; why not, before any work (and
    before `tsf report` or `tsf errors` goes to the background, so the person sees it)."""
    names = settings_champions(t)
    if names is None:
        return None
    if not (t / "champion/score.json").exists():
        raise cli.Failed(f"{t}: no champion yet: run `tsf report` first")
    prep = t / "autohelix/prep/config.yaml"
    agent = yaml.safe_load(prep.read_text())["agent"]["cli"] if prep.exists() else "claude-code"  # none: tsf init's
    if agent != "claude-code":
        raise cli.Failed(f"the error analysis needs Claude Code as its agent (autohelix/prep/config.yaml: {agent}): its "
                         "sandbox is what keeps an analyst from running models and from reading the other champions' "
                         "analyses, and other agents get no such settings")
    if not (chs := champions(t, names)):
        raise cli.Failed(f"{t}: no champion to analyse (settings.yaml error_analysis: {names})")
    return chs


def git(t: Path, *args) -> subprocess.CompletedProcess:
    return subprocess.run(cli.GIT + ["-C", str(t), *args], capture_output=True, text=True, check=False)


def restore(t: Path, start: str, why: str, also: tuple = ()):
    """errors/, the skill's copy, the guarded kit scripts and RESULT.md as they were at commit `start` (a step that
    failed half way leaves the previous analysis, and RESULT.md never points to an ERRORS.md that is gone), RESULT.md's
    line saying `why`; `also` (pool/, recipes/: clean when the step began, so anything there now is the step's) too."""
    (t / ".git/index.lock").unlink(missing_ok=True)  # a git of ours that a stop killed half way
    own = ("errors", SKILL_IN_TASK, "RESULT.md", *model_code(t), *also)
    paths = [p for p in own if (t / p).exists() or not git(t, "cat-file", "-e", f"HEAD:{p}").returncode]
    for p in paths:
        shutil.rmtree(t / p, ignore_errors=True) if (t / p).is_dir() else (t / p).unlink(missing_ok=True)
        if not git(t, "cat-file", "-e", f"{start}:{p}").returncode:
            subprocess.run(cli.GIT + ["-C", str(t), "checkout", start, "--", p], check=True, capture_output=True)
    kept = "the previous one is kept: errors/ERRORS.md" if (t / "errors/ERRORS.md").exists() else "none before it"
    add_result_line(t, f"failed ({why}); {kept}; the log: `tsf status {t}`")
    if staged := [p for p in paths if (t / p).exists() or not git(t, "ls-files", "--error-unmatch", p).returncode]:
        cli.commit(t, "Error analysis failed: errors/ and RESULT.md as before it", *staged)


STARTED = ".tsf/errors.start"  # a step under way: the commit it began from and what it may put back (gone at its end)
FROM = re.compile(r"from commit ([0-9a-f]{40})")  # in RESULT.md's running line too: a copy of the task has no .tsf/


def died(t: Path):
    """A step before this one that died half way (kill -9, out of memory, a restart: its STARTED file, or RESULT.md's
    running line in a copy, is still there, and the caller holds the task lock): its own files put back as they were
    when it began (the guarded kit scripts, pool/ and recipes/ too). Called by `tsf errors` and `tsf report`."""
    f = t / STARTED
    if f.exists():
        s = json.loads(f.read_text())
    else:
        lines = (t / "RESULT.md").read_text().splitlines() if (t / "RESULT.md").exists() else []
        m = FROM.search(lines[-1]) if lines and lines[-1].startswith(f"{LINE_START} running") else None
        if not m:
            return
        s = {"start": m[1], "also": []}
    print("errors: the previous analysis stopped half way; its files are put back first", flush=True)
    restore(t, s["start"], "stopped half way, without putting the task back", tuple(s["also"]))
    f.unlink(missing_ok=True)


def stopper(put_back):
    """The step's handler of a stop signal: the agents stopped, the task put back (put_back), the process ended."""
    def stop(signum, _frame):
        if STOPPING.is_set():  # a second signal while this stop runs: it is already under way
            return
        halt()  # no new run from now on
        cli.stop_children(signum)  # the agents and their runs (a start under way too: it holds GIT_LOCK)
        GIT_LOCK.acquire()  # a start or merge under way has ended: its process was stopped
        cli.stop_children(signum)  # one started just before the first look, if any: none can start now
        put_back(f"stopped by signal {signum}")
        os._exit(128 + signum)

    return stop


def run(t: Path, env: Path, parallel=False, out=None) -> bool:
    """The step on task t; False when settings.yaml switches it off. Failed half way, or stopped (`kill`: the signal
    tsf's own stop handler would take): everything put back (restore). `out` (a dict) gets how many champions were
    analysed (`analysed`, `champions`)."""
    chs = plan(t)
    if chs is None:
        print("errors: switched off (settings.yaml error_analysis: false)", flush=True)
        return False
    print(f"errors: {len(chs)} champion(s): {', '.join(c['name'] for c in chs)}", flush=True)
    with cli.task_lock(t, "errors"):
        STOPPING.clear()
        died(t)
        cli.migrate_agents(t)  # a task made before settings.yaml agents
        skill = skill_dir()
        start = git(t, "rev-parse", "HEAD").stdout.strip()
        also = tuple(p for p in ("pool", "recipes") if not git(t, "status", "--porcelain", "--", p).stdout)
        cli.write_json(t / STARTED, {"start": start, "also": also})  # before the step changes anything
        add_result_line(t, f"running (started {datetime.datetime.now():%Y-%m-%d %H:%M} from commit {start}; "
                           f"`tsf status {t}`)")
        if (t / "RESULT.md").exists():  # committed: AutoHelix starts no run on uncommitted tracked files
            cli.commit(t, "Error analysis: running", "RESULT.md")
        done = []

        def put_back(why):
            done.append(why)
            try:
                restore(t, start, why, also)
                (t / STARTED).unlink(missing_ok=True)  # put back: nothing left for the next step to do
            except Exception as e:  # noqa: BLE001 -- said, so that it does not hide why the step stopped
                with contextlib.suppress(OSError):  # SIGHUP: the terminal may be gone
                    print(f"errors: putting the task back failed too: {type(e).__name__}: {e}", file=sys.stderr,
                          flush=True)

        stop = stopper(put_back)
        main = threading.current_thread() is threading.main_thread()  # signals reach the main thread only
        prev = cli.on_stops(stop) if main else {}
        try:
            analysed = work(t, env, chs, skill, parallel)
            if out is not None:
                out.update(analysed=analysed, champions=len(chs))
        except BaseException as e:
            if not done:
                put_back("stopped" if isinstance(e, KeyboardInterrupt | SystemExit) else
                         " ".join(f"{type(e).__name__}: {e}".split()))  # one line; the full text is in the log
            raise
        finally:
            for s, h in prev.items():
                signal.signal(s, h)
        (t / STARTED).unlink(missing_ok=True)  # done
    return True


def work(t: Path, env: Path, chs: list, skill: Path, parallel=False):
    shutil.rmtree(t / "errors", ignore_errors=True)  # the previous analysis is in git
    shutil.rmtree(t / SKILL_IN_TASK, ignore_errors=True)
    shutil.copytree(skill, t / SKILL_IN_TASK, ignore=shutil.ignore_patterns("__pycache__"))
    meta = json.loads((t / "data/task.json").read_text())
    hist = t / HISTORY  # kept (and committed) for the analysts: they may run the skill's report again
    hist.parent.mkdir(parents=True)
    long_history(t, meta, hist)
    ctx0 = {"meta": meta, "metric": meta.get("metric") or "MASE", "skill": t / SKILL_IN_TASK, "history": hist}
    for c in chs:
        c["status"] = fea(t, env, c, ctx0)
        print(f"errors: {c['name']}: " + ("score reproduced" if c["status"]["reproduced"] else c["status"]["why"]),
              flush=True)
    ctx = context(t, chs)
    ctx["parallel"] = parallel
    data = analyse(t, env, chs, ctx)
    summary, problem = summarise(t, env, data) if data else ({"common": [], "own": {}}, "")
    if was := ctx.get("guarded"):  # after the summary agent too: it runs no model either
        unguard_code(t, was)
        cli.commit(t, "Error analysis: the scripts that run models as they were", *was)
    ctx.update(summary=summary, summary_problem=problem, groups=groups_of(summary, data))
    rejected = rejected_forms(t, chs)
    (t / "errors/hypotheses.json").write_text(json.dumps(hypotheses(summary, data, rejected), indent=1) + "\n")
    (t / "errors/ERRORS.md").write_text(render(t, chs, data, ctx))
    if bad := check.hypotheses(t / "errors", sorted(data), {ch: why for ch, (_, why) in rejected.items()}):
        raise cli.Failed(f"errors/hypotheses.json: {'; '.join(bad)}")  # code built it: a bug, not the agent's
    add_result_line(t)
    cli.commit(t, f"Error analysis: errors/ERRORS.md ({sum(c['analysis'] == 'accepted' for c in chs)} of {len(chs)} "
               "champions accepted)", "errors", "RESULT.md", *[k for c in chs for k in c.get("kept", [])])
    print(f"errors: {t / 'errors/ERRORS.md'}", flush=True)
    return len(data)
