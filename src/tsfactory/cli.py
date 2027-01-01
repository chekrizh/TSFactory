"""tsf: TSFactory. One forecasting task = one folder, its own git repository:

  tsf init DIR RAW... -m "what to forecast"   the task folder: raw files, the request, the kit
  tsf prep DIR        an agent writes prep.py (AutoHelix run `prep`), then prep.py builds data/ and the passport is checked
  tsf prep DIR --redo -m "answers"   the prep agent again, after the person answered PREP.md's questions
  tsf custom-baseline DIR SRC   an existing solution (a folder with forecast.py, or an earlier task's champion) as
                      a bar every result must beat, with its own branch, custom-baseline-branch, to improve it
  tsf train DIR       zero run (every model of each family with defaults; the custom baseline, if any), then one
                      AutoHelix run per family branch and the free branches (free-par; custom-baseline-branch), then
                      the pool (every attempt blended) and D-wabi-TSF, then the ensemble branch (improves the better blend)
  tsf batch ROOT      train and report every prepared task under ROOT, one after another, then a summary
  tsf status DIR      where the task is: prep, zero run, branches and their scores
  tsf report DIR      RESULT.md and champion/ (the best branch's recipe, forecast.py, score; when nothing beats the
                      best simple baseline and the custom baseline, the better of those two, and the report fails);
                      then `tsf errors` (in the background; --foreground waits for it)
  tsf errors DIR      error analysis: where each champion errs and what it may lack (errors/ERRORS.md,
                      errors/hypotheses.json): the forecast-error-analysis skill's report and one agent per champion

A task folder: what the user reads and owns at its top level (REQUEST.md, PREP.md, RESULT.md, raw/, prep.py, data/,
recipes/, champion/), the tool's own files in kit/ (see the task's README.md).
  tsf reproduce DIR   the champion's validation again: the same score
  tsf forecast DIR NEW_RAW OUT   the champion's forecast on fresh raw files (named as in raw/)
  tsf setup           build the shared environment now (otherwise the first prep or train does)
  tsf skill install --agent claude-code --scope user   the skill, so any agent session can drive tsf
  tsf                 (in a terminal) the task folders here, then an agent session with the skill

The heavy environment (Darts, torch, AutoHelix; the exact versions of recipe/requirements.lock) is built once and
shared by all tasks; model weights go to the usual Hugging Face cache. The agent is the user's own CLI
(claude, codex or opencode) with its own login.

prep, train, batch and errors take minutes to hours, so they run in the background and return at once: their output goes to
DIR/.tsf/<command>.log and `tsf status DIR` says whether they are still running. A caller with a time limit (an agent's
shell tool, an ssh session) cannot kill them halfway. --foreground keeps one attached to the terminal.

A Claude Code agent runs inside Claude Code's sandbox (see sandbox_settings), so it works when tsf is started from a chat that
checks permissions; a run whose agent is refused anyway stops after that iteration and says so."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import platform
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import yaml

from tsfactory import entry, skill
from tsfactory.recipe import settings as task_settings

PKG = Path(__file__).resolve().parent
RECIPE, PREP = PKG / "recipe", PKG / "prep"
FAMILIES = list(yaml.safe_load((RECIPE / "zero_models.yaml").read_text()))  # foundation, trees, neural, statistical
RECIPE_FILES = ("forecast.py", "metrics.py", "train_config.yaml", "MENU.md", "STRATEGY.md", "DARTS_REFERENCE.md",
                "validate.py", "run_pipeline.sh", "test_train.py", "zero_models.yaml", "zero_run.py", "check_passport.py",
                "forecast_new.py", "stages", "stage_gate.py", "tricks", "settings.py", "attempts.py", "pool.py",
                "dwabi_tsf.py", "score_server.py", "validation_windows.py", "baselines.py", "foundation_models.py")
PREP_FILES = ("PREP_TASK.md", "check_prep.sh")
KIT = "kit"  # the tool's own files in a task: one subfolder, so the task's top level is what the user reads and owns
TASK_README = """# Forecasting task (TSFactory)

Yours to read: REQUEST.md (what was asked), PREP.md (data decisions and open questions), RESULT.md (the result),
champion/ (the chosen recipe, its forecast.py and score). The data: raw/ (as given), prep.py (turns raw/ into data/),
data/ (the prepared task and its passport, task.json). The work: zero/ (every model with defaults), recipes/ (each
family's current recipe), autohelix/ (run configs; every run and iteration is in git and .autohelix/), pool/
(every attempt's forecasts blended after the branches: POOL.md, recipes/pool.yaml; D-wabi-TSF's median of the
pretrained models: dwabi_tsf.json, recipes/dwabi_tsf.yaml), free_par/ (the free branch's own forecasting code: any model, no
recipe menu; it runs beside the family branches), recipes/ensemble.yaml (the ensemble branch: starts as the better of
the two blends and improves the combination). With a custom baseline (`tsf custom-baseline`): custom_baseline/ (an
existing solution, the bar every result must beat; never edited) and custom_baseline_branch/ (its branch's copy, which
it improves).
settings.yaml: your choices for training (which models may run, CPU cores, a target score; where the validation windows
lie, `validation`); `tsf train` flags set the first ones.

kit/ is TSFactory's own code and docs (forecast.py, validate.py, the model menu, ...), copied in by `tsf init`; it
is not edited. `tsf status .` says where the task is.
"""
STUB = entry.STUB  # in the prep.py stub
PERMISSIVE = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"}  # as recipe/forecast.py
MIN_ITERATIONS = 7  # kit/stage_gate.py: 5 stages, one try each, + 2
DEFAULT_ITERATIONS = 10  # per family when no stop is given: earlier branches' last real gain came at iterations 7-12
CUSTOM, CUSTOM_BRANCH = "custom_baseline", "custom-baseline-branch"  # an existing solution (folder) and its branch
FREE = {"free-par": "free_par", CUSTOM_BRANCH: "custom_baseline_branch"}  # free branches (no family, no menu, no
# stage gate): their folders
ENSEMBLE = "ensemble"  # the branch after the pool: recipes/ensemble.yaml, a blend of what exists
GIT = ["git", "-c", "user.name=tsf", "-c", "user.email=tsf@localhost"]


class Failed(Exception):
    """A step that failed: main() prints the message, not a traceback."""


class NotAccepted(Failed):
    """`tsf report` found no result better than the bar: RESULT.md and champion/ are written (the bar), and it fails."""


def sh(*cmd, **kw):
    try:
        return subprocess.run([str(c) for c in cmd], check=True, **kw)
    except subprocess.CalledProcessError as e:
        raise Failed(f"`{' '.join(str(c) for c in cmd)}` failed (exit {e.returncode}); its output is above") from None
    except FileNotFoundError as e:
        raise Failed(f"{e.filename} not found: is it installed and on PATH?") from None


# ---- the shared environment


def rosetta() -> bool:
    """This Python is an x86_64 build running under Rosetta on an Apple Silicon Mac."""
    r = subprocess.run(["sysctl", "-n", "sysctl.proc_translated"], capture_output=True, text=True, check=False)
    return r.stdout.strip() == "1"


def lock() -> Path:
    """TSF_LOCK overrides it (a lock of your own, e.g. for another architecture)."""
    if os.environ.get("TSF_LOCK"):
        return Path(os.environ["TSF_LOCK"]).expanduser().resolve()
    return RECIPE / ("requirements.lock" if sys.platform == "darwin" else "requirements-linux.lock")


def no_lock_here() -> str | None:
    """Why no lock of tsf fits this machine, or None. The Mac lock is arm64 only: on an x86_64 Python it cannot
    resolve (Darts pins another numba for darwin x86_64), so building stops with what to do instead of uv's error."""
    if os.environ.get("TSF_LOCK") or sys.platform != "darwin" or platform.machine() == "arm64":
        return None
    if rosetta():
        return ("tsf runs on an x86_64 Python under Rosetta, and its Mac lock is for arm64. Reinstall tsf with an "
                "arm64 uv and Python: arch -arm64 sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh', then "
                "~/.local/bin/uv tool install --force --python cpython-3.12-macos-aarch64-none <the same tsf source>. "
                "Or set TSF_LOCK to a lock of your own for x86_64")
    return (f"tsf has no lock for an Intel Mac ({platform.machine()}): its Mac lock is for arm64 (Apple Silicon). "
            "Set TSF_LOCK to a lock of your own for this machine")


OVERRIDES = RECIPE / "overrides.txt"  # package pins that beat a package's own requirement (see the file)


def autohelix_spec() -> str:
    """First line of AUTOHELIX_VERSION (a pip spec); AUTOHELIX_SPEC overrides it (another version, a local path)."""
    return os.environ.get("AUTOHELIX_SPEC") or (PKG / "AUTOHELIX_VERSION").read_text().split()[0]


def cache_root() -> Path:
    """tsfactory's cache: the shared environments, the error-analysis skill (TSF_HOME overrides it)."""
    return Path(os.environ.get("TSF_HOME") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tsfactory")


def env_dir() -> Path:
    """One environment per lock + AutoHelix version: an upgrade that changes them builds a new one, tasks keep theirs."""
    key = hashlib.sha256(lock().read_bytes() + OVERRIDES.read_bytes() + autohelix_spec().encode()).hexdigest()[:12]
    return cache_root() / f"env-{key}"


def relink_libomp(env: Path):
    """lightgbm/xgboost load Homebrew's libomp, torch its own: two OpenMP runtimes segfault. Point both at torch's."""
    if sys.platform != "darwin":
        return
    sp = next((env / "lib").glob("python3*/site-packages"))
    for lib in [sp / "lightgbm/lib/lib_lightgbm.dylib", *sp.glob("xgboost/lib/libxgboost*.dylib")]:
        rel = os.path.relpath(sp / "torch/lib/libomp.dylib", lib.parent)
        sh("install_name_tool", "-change", "@rpath/libomp.dylib", f"@loader_path/{rel}", lib)
        sh("codesign", "-f", "-s", "-", lib)


def ensure_env() -> Path:
    env = env_dir()
    if (env / ".ready").exists():
        return env
    if why := no_lock_here():
        raise Failed(why)
    env.parent.mkdir(parents=True, exist_ok=True)
    with open(env.parent / f"{env.name}.lock", "w") as lk:  # two tsf commands at once: the second waits, then reuses
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not (env / ".ready").exists():
            build_env(env)
    return env


def build_env(env: Path):
    if not any(shutil.which(c) for c in ("c++", "g++", "clang++")):  # torch compiles some models' code at run time
        print("warning: no C/C++ compiler found (Mac: xcode-select --install; Linux: build-essential): models that "
              "compile at run time, such as TiRex-2, will fail", flush=True)
    from uv import find_uv_bin

    print(f"Building the shared environment once: {env}\n(from about 5 minutes on a Mac to 45 on Linux, 2 to 7 GB: the "
          "Linux lock brings PyTorch's CUDA libraries even without a GPU; most of it is download)", flush=True)
    shutil.rmtree(env, ignore_errors=True)
    uv = find_uv_bin()
    sh(uv, "venv", "-q", "--python", "3.12", env)
    try:  # no -q: a long silent download looks like a hang
        sh(uv, "pip", "install", "--python", env / "bin/python", "-r", lock(), "--override", OVERRIDES, autohelix_spec())
    except Failed as e:  # say which lock met which machine: a lock for another architecture fails to resolve
        py = ""
        with contextlib.suppress(OSError):
            py = subprocess.run([env / "bin/python", "-c", "import platform; print(platform.machine())"],
                                capture_output=True, text=True, check=False).stdout.strip()
        raise Failed(f"{e}\nThe lock used, {lock().name}, says: {lock().read_text().splitlines()[0].lstrip('# ')}\n"
                     f"The environment's Python is {sys.platform} {py or '?'}: if they differ, run tsf with a uv and "
                     "Python of the lock's architecture, or set TSF_LOCK to a lock for this one") from None
    relink_libomp(env)
    (env / ".ready").write_text(autohelix_spec() + "\n")


def in_env(env: Path) -> dict:
    """os.environ with the shared environment first on PATH: `python` in gates, observe commands and the agent's shell."""
    return {**os.environ, "VIRTUAL_ENV": str(env), "PATH": f"{env / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"}


# ---- long commands in the background


LONG = ("prep", "train", "batch", "errors")


def write_json(path: Path, obj: dict):
    """Whole or not at all: `tsf status` may read the job file while the run writes it."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def job_file(where: Path, command: str) -> Path:
    return where / ".tsf" / f"{command}.json"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def job_state(where: Path, command: str):
    """None (never started here), or the job's record with state running / finished / stopped (the process is gone
    without recording an exit: killed, or the machine restarted)."""
    f = job_file(where, command)
    if not f.exists():
        return None
    j = json.loads(f.read_text())
    if "exit" in j:
        j["state"] = "finished"
    else:  # no pid yet: it is just starting
        j["state"] = "running" if j.get("pid") is None or alive(j["pid"]) else "stopped"
    return j


def start_background(a, where: Path, argv=None, held=None):
    """Start this same command (or `argv`, a tsf command line) again with --foreground, detached from the caller (own
    session, output to a log), and return at once. Training outlives the 10-minute limit of an agent's shell tool,
    which would otherwise kill it. A job that takes the task lock (LOCKED) starts holding it: `held` (the caller's
    own, still held) or taken here, and handed to the job (task_lock), so no other command gets in between."""
    argv = argv or sys.argv[1:]
    j = job_state(where, a.command)
    if j and j["state"] == "running":
        raise Failed(f"`tsf {a.command}` is already running here (pid {j.get('pid')}, since {j['started']}); "
                     f"follow it with `tsf status {a.dir}`, its log is {j['log']}")
    if a.command == "batch":
        if not where.is_dir():
            raise Failed(f"{where} is not a folder")
        if not any((t / "data/task.json").exists() for t in entry.find_tasks(where)):
            raise Failed(f"no prepared task under {where}: run `tsf prep` on each task first")
    else:
        t = task(a.dir)  # not a task folder: say so now, not in a log
        if a.command == "train" and not (prep_written(t) and (t / "data/task.json").exists()):
            raise Failed(f"{t}: data/ is not built yet: run `tsf prep {a.dir}` first")  # a check of 0 s, not a job
    if a.command in LOCKED and held is None:
        with task_lock(where, a.command) as lk:
            return start_background(a, where, argv, lk)
    if held:
        name(held, a.command)
    (where / ".tsf").mkdir(exist_ok=True)
    log, jf = where / ".tsf" / f"{a.command}.log", job_file(where, a.command)
    write_json(jf, {"command": " ".join(["tsf", *argv]), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "log": str(log)})  # before the start: the run adds its exit to this file
    cmd = [sys.executable, "-m", "tsfactory.cli", *argv, "--foreground"]
    with open(log, "w") as out:
        lock = {"pass_fds": (held.fileno(),)} if held else {}
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, cwd=os.getcwd(),
                             start_new_session=True, **lock, env={
                                 **os.environ, "PYTHONUNBUFFERED": "1", "TSF_JOB": str(jf),
                                 **({LOCK_FD: str(held.fileno())} if held else {})})
    write_json(jf, {**json.loads(jf.read_text()), "pid": p.pid})
    print(f"`tsf {a.command}` runs in the background (pid {p.pid}); it takes minutes to hours.\n"
          f"log: {log}\nfollow: tsf status {a.dir}")


def descendants(pid: int) -> list:
    """The processes `pid` started, at any depth (a session of their own included), and the rest of its process group
    when it leads one (a background run does: children whose parent has already ended are in it)."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid="], capture_output=True, text=True, check=False).stdout
    rows = [tuple(map(int, x.split())) for x in out.splitlines() if len(x.split()) == 3]
    found = {p for p, _, g in rows if g == pid} if os.getpgid(0) == pid else set()
    tree, grew = {pid}, True
    while grew:
        new = {p for p, pp, _ in rows if pp in tree} - tree
        tree, grew = tree | new, bool(new)
    return sorted((found | tree) - {pid})


def stop_with_children(signum, _frame):
    """`kill <pid>` of a run (the pid `tsf status` shows) stops what it started too: the zero run's model training, the
    AutoHelix runs and their agents would go on without it. They get the same signal, and those still there 10 s later
    are killed. The run ends as a killed process does (no exit recorded: `tsf status` says STOPPED)."""
    stop_children(signum)
    os._exit(128 + signum)


STOPS = (signal.SIGTERM, signal.SIGHUP)  # `kill`; the terminal of a --foreground run closed


def on_stops(handler) -> dict:
    """`handler` for the STOPS; a hang-up that is ignored (`nohup tsf ... --foreground`) stays ignored. Returns the
    handlers before, to put back."""
    return {s: signal.signal(s, handler) for s in STOPS
            if not (s == signal.SIGHUP and signal.getsignal(s) == signal.SIG_IGN)}


def stop_children(signum):
    """What this process started gets SIGTERM (a plain stop, whatever stopped this one); those still there 10 s later
    are killed."""
    kids = descendants(os.getpid())
    with contextlib.suppress(OSError):  # SIGHUP: the terminal may be gone
        print(f"tsf: stopped (signal {signum}); stopping the {len(kids)} process(es) it started", flush=True)
    for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 0)):
        kids = [p for p in kids if alive(p)]
        for p in kids:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(p, sig)
        end = time.time() + wait
        while time.time() < end and any(alive(p) for p in kids):
            with contextlib.suppress(ChildProcessError):
                while os.waitpid(-1, os.WNOHANG)[0]:  # our own children: reaped, so that they count as gone
                    pass
            time.sleep(0.1)


def job_line(where: Path, command: str):
    j = job_state(where, command)
    if not j:
        return None
    if j["state"] == "running":
        tail = [x for x in Path(j["log"]).read_text(errors="replace").splitlines() if x.strip()][-1:] \
            if Path(j["log"]).exists() else []
        return f"{command}: RUNNING since {j['started']} (pid {j.get('pid')})" + (f"; last log line: {tail[0]}" if tail
                                                                              else "")
    if j["state"] == "stopped":
        return f"{command}: STOPPED before it finished (started {j['started']}): killed or the machine restarted; " \
               f"see {j['log']}, then run it again (finished steps are kept)"
    return f"{command}: finished {j['finished']}, " + ("OK" if j["exit"] == 0 else f"FAILED (exit {j['exit']}); see "
                                                        f"{j['log']}")


# ---- the task folder


def task(path) -> Path:
    t = Path(path).resolve()
    if not entry.is_task(t):
        sys.exit(f"{t} is not a task folder (make one with `tsf init`)")
    return t


def copy(src: Path, dst: Path):
    """A file, or a folder (kit/stages/) without its caches."""
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    else:
        shutil.copy(src, dst)


def commit(t: Path, msg: str, *paths):
    sh(*GIT, "-C", t, "add", "-A", *paths)
    if subprocess.run(GIT + ["-C", str(t), "diff", "--cached", "--quiet"], check=False).returncode:
        sh(*GIT, "-C", t, "commit", "-qm", msg)


def render(tmpl: Path, **values) -> str:
    s = tmpl.read_text()
    for k, v in values.items():
        s = s.replace("{" + k + "}", v)
    return s


AGENT_KEYS = ("model", "effort")  # the agent settings settings.yaml `agents` sets (AutoHelix agent.model, agent.effort)


def agents_for(t: Path, role: str) -> dict:
    """The model and effort of ROLE's agent from settings.yaml `agents`: its default, then the role's own entry
    (a key neither gives: none, the agent CLI's own)."""
    ag = task_settings.load(t).get("agents") or {}
    out = {}
    for layer in (ag.get("default"), ag.get(role)):
        out.update({k: str(v) for k, v in (layer or {}).items() if k in AGENT_KEYS and v not in (None, "")})
    return out


def set_agent(t: Path, config: str, role: str | None = None) -> bool:
    """autohelix/CONFIG/config.yaml's agent model and effort set from settings.yaml `agents` for ROLE (default: the
    config's name; the error analysts' configs, one per champion, share one role); the rest of the file as it was.
    True if it changed. Without the config: False."""
    c = t / "autohelix" / config / "config.yaml"
    if not c.exists():
        return False
    lines = c.read_text().splitlines(keepends=True)
    if "agent:\n" not in lines:
        return False
    i = lines.index("agent:\n") + 1
    j = next((k for k in range(i, len(lines)) if not lines[k].startswith("  ")), len(lines))
    block = [ln for ln in lines[i:j] if not ln.startswith(tuple(f"  {k}:" for k in AGENT_KEYS))]
    at = next((k + 1 for k, ln in enumerate(block) if ln.startswith("  cli:")), 0)
    block[at:at] = [f"  {k}: {v}\n" for k, v in agents_for(t, role or config).items()]
    new = "".join(lines[:i] + block + lines[j:])
    if new == c.read_text():
        return False
    c.write_text(new)
    return True


def migrate_agents(t: Path) -> None:
    """A task made before settings.yaml `agents` (TSFactory 0.11.9 and earlier): its configs' models, a changed one
    included, become `agents` (default: the first family's; a role whose model differs gets its own entry), written
    once. Effort from then on: the default's, high for Claude Code."""
    s = task_settings.load(t)
    if s.get("agents") is not None:
        return
    cfgs = {c.parent.name: yaml.safe_load(c.read_text()).get("agent") or {}
            for c in sorted((t / "autohelix").glob("*/config.yaml"))}
    fam = next((cfgs[f] for f in FAMILIES if f in cfgs), next(iter(cfgs.values()), {}))
    default = ({"model": fam["model"]} if fam.get("model") else {}) | (
        {"effort": "high"} if fam.get("cli") == "claude-code" else {})
    ag = {"default": default}
    for role, c in cfgs.items():
        if c.get("model") and c["model"] != default.get("model"):
            ag[role] = {"model": c["model"]}
    s["agents"] = ag
    task_settings.save(t, s)
    commit(t, "Settings: agents (each agent's model and effort, from the task's configs)", "settings.yaml")


def prep_written(t: Path) -> bool:
    return STUB not in (t / "prep.py").read_text()


def autohelix_run(t: Path, env: Path, config: str, a, land_manual=False, log=None, lock=None, run=None, role=None,
                  no_report=False) -> int:
    """One AutoHelix run of autohelix/CONFIG; it lands its accepted code on the checked-out branch (--land auto).
    Watched: once an iteration's agent is refused its tools, the run is asked to stop after that iteration (the rest
    would be refused too and cost money for nothing); it then counts as failed. With `lock` (held by whoever commits
    to the task while runs go on), the run starts under it: AutoHelix refuses a checkout with staged files, so the
    lock is held until the run's folder exists (made after that check). `run` (a dict) gets the run's folder. `role`:
    settings.yaml agents' entry (default: the config's name). no_report: no AutoHelix run summary (an agent's cost)."""
    n = a.iterations
    if n is None and not (a.time or a.cost):  # no stop given: the default count; with --time or --cost only, no count
        n = 3 if config == "prep" else DEFAULT_ITERATIONS
    if n is not None and config in FAMILIES and int(n) < MIN_ITERATIONS:  # the stage gate: one try per stage + 2
        print(f"{config}: -n {n} raised to {MIN_ITERATIONS} (one try per recipe stage + 2)", flush=True)
        n = MIN_ITERATIONS
    cmd = [env / "bin/autohelix", "run", config, "--why", f"tsf {a.command}"] + (["-n", n] if n is not None else [])
    cmd += ["--land", "manual"] if land_manual else []
    cmd += ["--no-report"] if no_report else []
    cmd += ["--time", a.time] if a.time else []
    cmd += ["--cost", a.cost] if a.cost else []
    runs = t / ".autohelix/runs"

    def mine():  # this run's folder; runs started under the lock appear one at a time, so the new one is this one
        return next(iter(set(runs.glob("[!.]*")) - before), None)

    with lock or contextlib.nullcontext():
        if set_agent(t, config, role):  # settings.yaml agents changed since the config was written
            commit(t, f"{config}: agent from settings.yaml agents", f"autohelix/{config}", "settings.yaml")
        before = set(runs.glob("[!.]*"))
        p = subprocess.Popen([str(c) for c in cmd], cwd=t, env=in_env(env), stdout=log, stderr=log)
        while lock and p.poll() is None and not mine():
            time.sleep(0.2)
    rd, stopped = mine(), False
    while p.poll() is None:
        time.sleep(WATCH)
        rd = rd or mine()
        if not stopped and rd and any(denied(x) for x in rd.glob("iterations/*/agent.log")):
            print(f"{config}: the {DENIED}; stopping the run after this iteration", flush=True)
            subprocess.run([str(env / "bin/autohelix"), "stop", rd.name, "--why", DENIED], cwd=t, env=in_env(env),
                           check=False)
            stopped = True
    rd = rd or mine()
    if run is not None:
        run["dir"] = rd
    # AutoHelix's run summary (sandbox_settings' one exception): its agent ran (its log is there) but AutoHelix did not
    # record a saved summary after it (.internal/report.json, written once report.md is in place): the draft was not
    # saved, and the run page shows no summary.
    if rd and (rl := rd / "logs/report.log").exists() and (
            not (ri := rd / ".internal/report.json").exists() or ri.stat().st_mtime < rl.stat().st_mtime):
        print(f"{config}: WARNING: AutoHelix's run summary was not saved (see {rl}); the run page shows no summary. "
              "If AutoHelix was updated, the draft's path in sandbox_settings() may be out of date.", flush=True)
    return p.returncode or int(stopped)


# ---- the agent's permissions


DENIED = "agent was denied permissions"
WATCH = 10  # seconds between looks at a running AutoHelix run's agent logs
def denied(log: Path) -> bool:
    """The agent's log (Claude Code's stream-json) shows it could not work: its result's permission_denials hold a refused
    file edit in its working copy (one outside is refused by design: sandbox_settings), or 3 or more refused commands
    making at least half of its tool calls. A few refused commands are normal
    in the sandbox (the agent retries them in another form and goes on: favorita 2026-12-11, 2-5 refusals among ~25
    calls per iteration of agents that worked), so they are not flagged. Its permission mode says nothing: a sandboxed agent started from a chat
    reports `default` and works. Other CLIs' logs have none: never flagged."""
    try:
        lines = log.read_text(errors="replace").splitlines()
    except OSError:
        return False
    cwd = ""
    def mine(x):  # a refused edit of a file in the agent's working copy (or with no path given)
        p = str((x.get("tool_input") or {}).get("file_path") or "")
        return not (cwd and os.path.isabs(p)) or p.startswith(cwd.rstrip("/") + "/")
    for x in lines:
        if '"cwd"' in x and '"init"' in x:
            with contextlib.suppress(ValueError):
                cwd = json.loads(x).get("cwd") or cwd
        if '"permission' not in x:
            continue
        try:
            e = json.loads(x)
        except ValueError:
            continue
        d = e.get("permission_denials") or []
        calls = sum(y.count('"type":"tool_use"') + y.count('"type": "tool_use"') for y in lines)
        if (len(d) >= 3 and len(d) * 2 >= calls) or any(
                x.get("tool_name") in ("Edit", "Write", "MultiEdit", "NotebookEdit") and mine(x)
                for x in d if isinstance(x, dict)):
            return True
    return False


# Credentials an agent never reads (its shell, its file tools), wherever they are on this machine. Generic: tsf runs
# on any machine. A missing path is fine.
SECRET_FILES = ["~/.ssh", "~/.aws", "~/.gnupg", "~/.netrc", "~/.git-credentials", "~/.pypirc", "~/.npmrc", "~/.docker",
                "~/.kaggle", "~/.config/gh", "~/.config/anthropic", "~/.config/openrouter", "~/.config/opencode",
                "~/.config/goose", "~/.claude", "~/.claude.json", "~/.cache/huggingface/token"]
SECRET_VARS = ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "OPENAI_API_KEY",
               "OPENROUTER_API_KEY", "GH_TOKEN", "GITHUB_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "KAGGLE_KEY",
               "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "SSH_AUTH_SOCK",
               "CLAUDE_CODE_MESSAGING_TOKEN"]


def shared_reads() -> list:
    """What an agent reads outside its working copy: the shared environment (its Python is uv's, linked from it) and
    the model caches the checks fill (Hugging Face, torch)."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    hf = Path(os.environ.get("HF_HOME") or cache / "huggingface")
    uv_python = Path(os.environ.get("UV_PYTHON_INSTALL_DIR") or Path.home() / ".local/share/uv/python")
    return [env_dir(), uv_python, hf, Path(os.environ.get("TORCH_HOME") or cache / "torch")]


def copies(task: Path) -> Path:
    """The folder AutoHelix makes this task's agent copies in (autohelix runs.copies_base and project_key): the
    sandbox's read rules take absolute paths only, and the copy is where the agent works.
    ponytail: mirrors AutoHelix's naming (the pinned version); test_permissions checks it against AutoHelix itself."""
    base = os.environ.get("AUTOHELIX_COPIES_ROOT") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") if os.path.isabs(os.environ.get("XDG_CACHE_HOME", "")) else
        os.path.join(os.path.expanduser("~"), ".cache"), "autohelix", "copies")
    project = task.resolve()
    name = re.sub(r"[^A-Za-z0-9._-]", "_", project.name)[:40].lstrip(".") or "project"
    return Path(os.path.realpath(os.path.expanduser(base))) / f"{name}-{hashlib.sha256(os.fsencode(project)).hexdigest()[:8]}"


def sandbox_settings(task: Path) -> dict:
    """The settings every Claude Code agent of the task starts with (AutoHelix merges its own hooks into them). Why:
    AutoHelix starts the agent with --dangerously-skip-permissions, but a `claude` started from a Claude Code chat that
    checks permissions does not get that skip, and every edit and command would be refused. In the sandbox its shell
    commands run without asking but can write only to its working copy (AutoHelix starts it in a copy of the task)
    and Claude Code's own per-user temp folder ($TMPDIR): nothing else, not the shared environment, the model weights
    or other tasks. They read as before (the shared environment, cached model weights); a model whose weights are not
    cached yet cannot be downloaded by the agent, only by the checks and the zero run, which run outside the sandbox.
    It reads anywhere (Read, Glob, Grep), as before; its file tools (Edit, Write) change only this task's agent copies
    (its own wherever its shell has gone, by absolute path): the permission mode that skips every check
    (AutoHelix starts the agent with it) is switched off, so a file outside is refused, not asked for (`claude -p`).
    The network stays open (external data, web tools allowed); on macOS worker processes are off (see env). Written inline into the configs by `tsf init`, not as a file: AutoHelix also starts
    agents in copies of the task (its report step), where a task-relative file would be missing.
    One exception, temporary, for AutoHelix 0.2.0 report.py; remove when AutoHelix writes the summary inside its copy:
    AutoHelix's summary agent (end of each segment, in a copy of its own) writes its draft by absolute path into this
    task's run folder, `.autohelix/runs/<run>/.internal/report.draft.md`; it may write exactly that file there (an Edit rule:
    a Write rule is not enough for a path outside the working copy; it also lets the sandboxed shell write that one file).
    The task's absolute path is written at `tsf init`: a moved task folder loses the summary (autohelix_run says so)."""
    draft = f"Edit(/{task.resolve()}/.autohelix/runs/*/.internal/report.draft.md)"  # `//`: absolute; Edit covers Write
    # The agent's own copy by absolute path (AutoHelix's <copies>/<run>/iter-N-<call>; which one is known only at run
    # time): `./**` alone follows the shell's current folder, so after a `cd` into a subfolder the agent could not write
    # its notes at the copy's root (issue #14). Still no file outside this task's copies.
    copy = f"Edit(/{copies(task)}/**)"
    # + this task's AutoHelix run folders (the summary agent reads the run's history, notes and logs) and its git
    # objects (an agent copy's git borrows them: git log and diff in the copy read them)
    reads = [str(p) for p in shared_reads()] + [str(task.resolve() / ".autohelix/runs"), str(task.resolve() / ".git/objects")]
    return {"sandbox": {"enabled": True, "autoAllowBashIfSandboxed": True, "allowUnsandboxedCommands": False,
                        "failIfUnavailable": True,  # no sandbox on the machine: refuse to start, never run unconfined
                        "network": {"allowedDomains": ["*"]},
                        # the shell reads the working copy (the current folder), the shared environment and the model
                        # caches; nothing else in the home folder, and no credentials anywhere
                        "filesystem": {"denyRead": ["~/"], "allowRead": [str(copies(task)), *reads]},
                        "credentials": {"files": [{"path": f, "mode": "deny"} for f in SECRET_FILES],
                                        "envVars": [{"name": v, "mode": "deny"} for v in SECRET_VARS]}},
            "permissions": {"allow": ["Read", "Glob", "Grep", "Edit(./**)", copy, draft,  # Edit covers Write
                                      "WebFetch", "WebSearch", "mcp__tsf__score"],  # score_mcp's tool
                            # file tools read only the working copy and these folders (Read above means "there")
                            "blockReadsOutsideWorkingDirectories": True, "additionalDirectories": reads,
                            "deny": [f"Read({f})" for f in SECRET_FILES],
                            "disableBypassPermissionsMode": "disable"},
            # The macOS sandbox refuses the semaphores that joblib/loky's worker processes need (PermissionError):
            # there joblib runs in one process. Only the agent's own tries are affected; the scoring checks run
            # outside the sandbox with the recipe's n_jobs. Linux's sandbox (bubblewrap) runs loky's workers, so the
            # flag is set on macOS only: on Linux it would cut the agent's tries to one core.
            # TSF_AGENT_SHELL: validate.py refuses to run in the agent's shell and names the `score` tool (score_mcp)
            # GIT_CONFIG_GLOBAL: git in the sandbox would fail reading the person's ~/.gitconfig (home is closed)
            "env": {**({"JOBLIB_MULTIPROCESSING": "0"} if sys.platform == "darwin" else {}),
                    "TSF_AGENT_SHELL": "1", "GIT_CONFIG_GLOBAL": "/dev/null"}}


def seconds(limit: str) -> float:
    """A time limit as the configs write it (2h, 90m, 600s, 600) in seconds."""
    return float(limit[:-1]) * {"s": 1, "m": 60, "h": 3600}[limit[-1]] if limit[-1] in "smh" else float(limit)


def score_mcp(agent_timeout: str) -> str:
    """--mcp-config for the recipe branches' Claude Code agents: kit/score_server.py, the `score` tool. Claude Code starts
    it outside its sandbox, in the agent's working copy, with `python` from the shared environment (first on PATH),
    so the agent's tries on the inner windows get worker processes and the GPU. Its per-server timeout is the turn
    limit: a long try is not cut as idle (stdio default: 30 minutes); the server stops a try itself before the turn
    ends."""
    return json.dumps({"mcpServers": {"tsf": {"type": "stdio", "command": "python",
                                              "args": ["kit/score_server.py", "--turn", agent_timeout],
                                              "timeout": int(seconds(agent_timeout) * 1000)}}})


def score_server_ok(t: Path, env: Path) -> str:
    """The scoring tool's server answers in the task (as Claude Code starts it, from the shared environment): '' or
    what went wrong. Without it the recipe agents could not score their variants (their shell refuses validate.py)."""
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
    try:
        r = subprocess.run(["python", f"{KIT}/score_server.py"], cwd=t, env=in_env(env), capture_output=True,
                           text=True, timeout=60, input="".join(json.dumps(m) + "\n" for m in msgs))
        tools = [x["name"] for x in json.loads(r.stdout.splitlines()[-1])["result"]["tools"]]
    except (OSError, ValueError, KeyError, IndexError, subprocess.TimeoutExpired) as e:
        return f"the scoring tool's server (kit/score_server.py) does not answer: {type(e).__name__} {e}"
    return "" if tools == ["score"] else f"the scoring tool's server lists {tools}, not ['score']"


def sandbox_tools() -> str:
    """Linux: Claude Code's sandbox needs bubblewrap and socat (macOS has its own). A warning, or ''."""
    missing = [c for c in ("bwrap", "socat") if sys.platform.startswith("linux") and not shutil.which(c)]
    return (f"warning: {' and '.join(missing)} not found: Claude Code's sandbox, which the agents run in, needs them "
            "(Debian/Ubuntu: sudo apt-get install bubblewrap socat; Fedora: sudo dnf install bubblewrap socat)"
            if missing else "")


def cmd_init(a):
    t = Path(a.dir).resolve()
    if t.exists() and any(t.iterdir()):
        sys.exit(f"{t} exists and is not empty")
    if missing := [p for p in a.raw if not Path(p).exists()]:
        sys.exit(f"not found: {', '.join(missing)}")
    try:
        make_task(t, a)
    except BaseException:  # a half-made folder would block the next `tsf init` of the same name
        shutil.rmtree(t, ignore_errors=True)
        raise
    print(f"{t}\nnext: tsf prep {a.dir}")
    if not skill.installed(Path.cwd()):  # run by hand or by an agent without the skill: it misses the starting questions
        print("note: no agent has the TSFactory skill installed, so an agent driving tsf does not know its starting "
              "questions (machine load, when to stop, models left off): `tsf skill install --agent claude-code "
              "--scope user` (or codex / opencode)")


def make_task(t: Path, a):
    request = Path(a.request_file).read_text() if a.request_file else a.request
    raw = t / "raw"
    raw.mkdir(parents=True)
    for p in map(Path, a.raw):  # a folder's contents, or single files, go into raw/
        if p.is_dir():
            shutil.copytree(p, raw, dirs_exist_ok=True)
        else:
            shutil.copy2(p, raw / p.name)
    (t / "REQUEST.md").write_text(request.strip() + "\n")
    (t / KIT).mkdir()
    for f in RECIPE_FILES:
        copy(RECIPE / f, t / KIT / f)
    for f in PREP_FILES:
        shutil.copy(PREP / f, t / KIT / f)
    shutil.copy(PREP / "prep.py", t / "prep.py")  # the task's own code (the agent writes it): top level, with its data
    (t / "README.md").write_text(TASK_README)
    (t / "PREP.md").write_text("# Data preparation decisions\n")
    claude = a.agent == "claude-code"
    default = {"model": a.model or ("claude-sonnet-5-5" if claude else ""),
               "effort": a.effort or ("high" if claude else "")}
    prep = a.prep_model or ("claude-opus-5-5" if claude and not a.model else "")  # prep errors are about meaning, silent
    agents = {"default": {k: v for k, v in default.items() if v}} | ({"prep": {"model": prep}} if prep else {})
    task_settings.save(t, {**task_settings.DEFAULT, "agents": agents})
    shutil.copy(RECIPE / "gitignore.txt", t / ".gitignore")
    # --strict-mcp-config: none of the person's own MCP servers (mail, calendar, ...) reach the agents
    args = ["--settings", json.dumps(sandbox_settings(t)), "--strict-mcp-config"]
    extra = f"  extra_args: {json.dumps(args)}\n" if claude else ""  # prep: no scoring tool
    recipe_extra = f"  extra_args: {json.dumps(args + ['--mcp-config', score_mcp(a.agent_timeout)])}\n" if claude else ""
    (t / "autohelix/prep").mkdir(parents=True)
    (t / "autohelix/prep/config.yaml").write_text(render(
        PREP / "config.yaml.tmpl", agent=a.agent, agent_timeout=a.agent_timeout, extra_args=extra))
    set_agent(t, "prep")
    for family in FAMILIES:
        (t / "autohelix" / family).mkdir()
        (t / "autohelix" / family / "config.yaml").write_text(render(
            RECIPE / "config.yaml.tmpl", family=family, agent=a.agent, agent_timeout=a.agent_timeout,
            extra_args=recipe_extra,
            pipeline_timeout=a.pipeline_timeout))
        set_agent(t, family)
    sh(*GIT, "-C", t, "init", "-q", "-b", "main")
    commit(t, f"Task: raw files, request, TSFactory kit (AutoHelix {autohelix_spec()})")


def cmd_prep(a):
    t, env = task(a.dir), ensure_env()
    with task_lock(t, "prep"):  # it commits: not while another command changes the task
        prep(t, env, a)


def prep(t: Path, env: Path, a):
    migrate_agents(t)
    if a.request and not a.redo:
        sys.exit("-m goes with --redo: the answers are for a new prep run")
    if a.redo:  # the agent writes prep.py again; the earlier one stays in git history, PREP.md keeps its questions
        if a.request:
            with open(t / "REQUEST.md", "a") as f:
                f.write(f"\n## Answers to the prep questions\n\n{a.request.strip()}\n")
        shutil.copy(PREP / "prep.py", t / "prep.py")
        commit(t, "Prep redo: prep.py back to the stub" + (", answers in REQUEST.md" if a.request else ""))
    if not prep_written(t):
        autohelix_run(t, env, "prep", a)
        if not prep_written(t):
            sys.exit("prep.py is still the stub: the prep run did not land it (see `tsf status`, `autohelix view`)")
    with tempfile.TemporaryDirectory() as tmp:  # prep.py into a fresh folder, checked, then it becomes data/
        sh("python", "prep.py", Path(tmp) / "task", cwd=t, env=in_env(env))
        sh("python", f"{KIT}/check_passport.py", Path(tmp) / "task", ".", "--prep", cwd=t, env=in_env(env))
        shutil.rmtree(t / "data", ignore_errors=True)
        shutil.copytree(Path(tmp) / "task", t / "data")
    commit(t, "Prepared data: prep.py -> data/ (passport OK)", "data", "prep.py", "PREP.md")  # a prep.py written by
    # hand (no agent) is committed too: AutoHelix runs refuse uncommitted changes
    print(f"data/ ready ({t / 'data'})\nnext: tsf train {a.dir}")


def cmd_custom_baseline(a):
    """custom_baseline/ from SRC: a folder whose forecast.py follows the free branch's contract (copied as it is), or an
    earlier task folder (its champion/ and kit/, run by kit's custom_forecast.py; source.json for the reproduction
    check in the zero run). Kept only if it forecasts one validation window; committed. The next `tsf train` scores it
    in the zero run, blends it in the pool and starts its branch, custom-baseline-branch, from a copy of it."""
    t = task(a.dir)
    with task_lock(t, "custom-baseline"):  # it commits: not while another command changes the task
        custom_baseline(t, a)


def custom_baseline(t: Path, a):
    src = Path(a.src).resolve()
    if not (t / "data/task.json").exists():
        raise Failed(f"{t}: no data/ yet: run `tsf prep` first (the custom baseline is checked on a validation window)")
    if "--custom" not in (t / KIT / "zero_run.py").read_text():
        raise Failed(f"{t}: its kit/ is older than custom baselines (tsf 0.9.0): make a new task with `tsf init`")
    if (t / CUSTOM).exists() and not a.replace:
        raise Failed(f"{t} already has a custom baseline ({CUSTOM}/SOURCE.md); give --replace to change it")
    earlier = (src / "champion/score.json").exists()
    if not earlier and not (src / "forecast.py").is_file():
        raise Failed(f"{src}: neither a folder with forecast.py (python forecast.py WINDOW_DIR, see `tsf custom-baseline "
                     "--help`) nor a task folder with a champion (champion/score.json, from `tsf report`)")
    new = t / ".tsf" / f"{CUSTOM}.new"  # checked before it replaces anything
    shutil.rmtree(new, ignore_errors=True)
    note = ["# Custom baseline", "", f"From: {src}", f"Added: {time.strftime('%Y-%m-%d')}"]
    if earlier:  # the earlier task's champion as it was delivered, with that task's own kit (the code it ran with)
        copy(src / "champion", new / "champion")
        copy(src / KIT, new / KIT)
        shutil.copy(RECIPE / "custom_forecast.py", new / "forecast.py")
        sc = json.loads((src / "champion/score.json").read_text())
        plan = next((json.loads(p.read_text()).get("window_plan") for p in sorted(src.glob("zero/*/results.json"))),
                    None)
        (new / "source.json").write_text(json.dumps({"score": sc.get("valid_score"), "metric": sc.get("metric"),
                                                     "cuts": (plan or {}).get("cuts"), "champion": sc.get("from")},
                                                    indent=2) + "\n")
        note += [f"An earlier TSFactory task's champion ({sc.get('family')}, {sc.get('from')}): {sc.get('metric')} "
                 f"{sc.get('valid_score')} there; whether it reproduces here: zero/{CUSTOM}/RESULTS.md."]
    else:
        copy(src, new)
    note += [f"Note: {a.note}"] if a.note else []
    (new / "SOURCE.md").write_text("\n".join(note) + "\n")
    env = ensure_env()
    try:
        sh("python", f"{KIT}/validate.py", "--windows", "1", cwd=t,
           env={**in_env(env), "FORECAST": str(new.relative_to(t) / "forecast.py"), "RECIPE": "",
                "AUTOHELIX_PREVIOUS": "/nonexistent"})
    except Failed:
        shutil.rmtree(new, ignore_errors=True)
        raise Failed(f"{src}: its forecast failed on the last validation window (output above); nothing kept") from None
    gone = [p for p in (t / CUSTOM, t / "zero" / CUSTOM, t / FREE[CUSTOM_BRANCH]) if p.exists()]
    for p in gone:  # --replace: the old one, its score and its branch's copy (all in the task's git history)
        shutil.rmtree(p)
    new.rename(t / CUSTOM)
    tracked = [p.relative_to(t) for p in gone if p != t / CUSTOM and not subprocess.run(
        [*GIT, "-C", str(t), "ls-files", "--error-unmatch", p], capture_output=True, check=False).returncode]
    commit(t, f"Custom baseline from {src.name}", CUSTOM, *tracked)
    print(f"{t / CUSTOM}: the custom baseline; `tsf train {a.dir}` scores it (zero/{CUSTOM}/) and starts "
          f"{CUSTOM_BRANCH} from a copy of it" + (f"; replaced the old one ({', '.join(p.name for p in gone)} are in "
                                                  "the task's git history)" if gone else ""))


def cmd_train(a):
    t = task(a.dir)
    failed = train(t, ensure_env(), a)
    if a.zero_only:
        print(f"zero run done{'; failed: ' + ', '.join(failed) if failed else ''}\nnext: tsf train {a.dir} (the branches), "
              "or copy the folder first to compare agent models")
        sys.exit(1 if failed else 0)
    print(f"branches done{'; failed: ' + ', '.join(failed) if failed else ''}\nnext: tsf report {a.dir}")
    sys.exit(1 if failed else 0)


TASK_LOCK = ".tsf/train.lock"  # one command that changes the task at a time (task_lock; its name: kept from before)


@contextlib.contextmanager
def task_lock(t: Path, command: str):
    """Held while `command` changes the task (its git included); another one refuses, naming who holds it. A job
    start_background started gets the lock already held (TSF_LOCK_FD): it takes that one over, so the task is never
    free between the start and the job's own step. Yields the lock file (start_background hands it on)."""
    (t / ".tsf").mkdir(exist_ok=True)
    fd = handed(t)
    with os.fdopen(fd, "a+") if fd is not None else open(t / TASK_LOCK, "a+") as lk:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lk.seek(0)
            who = (lk.read().split() or ["train"])[0]  # a lock of a tsf before this one: only train took it
            raise Failed(f"`tsf {who}` is already running in {t}; follow it with `tsf status {t}`, then run "
                         f"`tsf {command}` again") from None
        name(lk, command)
        from tsfactory import errors
        errors.died(t)  # an error analysis that died half way: put back before this command commits anything
        yield lk


def handed(t: Path):
    """The lock start_background handed to this job (TSF_LOCK_FD), if it is this task's lock file; kept from the job's
    own children. None otherwise (a stale or foreign value is left alone)."""
    fd = os.environ.pop(LOCK_FD, "")
    if not fd.isdigit():
        return None
    try:
        same = os.path.samestat(os.fstat(int(fd)), os.stat(t / TASK_LOCK))
    except OSError:
        return None
    if same:
        os.set_inheritable(int(fd), False)
    return int(fd) if same else None


LOCK_FD = "TSF_LOCK_FD"
LOCKED = ("prep", "train", "errors")  # the background jobs that take the task lock: started holding it


def name(lk, command: str):
    """The task lock's holder, as a refusal names it, and its pid (`tsf status` sees from it whether it still runs)."""
    lk.truncate(0)
    lk.write(f"{command} {os.getpid()}\n")
    lk.flush()


def holder(t: Path):
    """The pid of the task lock's holder if it still runs, read without taking the lock (a look must not refuse a
    command that starts at that moment); None when none does."""
    f = t / TASK_LOCK
    words = f.read_text().split() if f.exists() else []
    pid = int(words[1]) if len(words) > 1 and words[1].isdigit() else None
    return pid if pid and alive(pid) else None  # ponytail: a reused pid reads as running; flock it if that bites


def lock_free(t: Path, command: str):
    """Refuses (Failed) now if another command holds the task, before a background job is started for `command`."""
    with task_lock(t, command):
        pass


def train(t: Path, env: Path, a) -> list:
    """Zero run of each family not run yet and one AutoHelix run per family, each starting once its zero run is done;
    returns the families whose run failed. One train at a time per task, in the background or not."""
    print(f"tsf {skill.release()}", flush=True)  # the version in the run's log: what a result was made with
    with task_lock(t, "train"):
        return train_locked(t, env, a)


def train_locked(t: Path, env: Path, a) -> list:
    if not (t / "data/task.json").exists():
        raise Failed(f"{t}: no data/ yet: run `tsf prep` first")
    if (any("score_server.py" in c.read_text() for c in (t / "autohelix").glob("*/config.yaml"))
            and (why := score_server_ok(t, env))):
        raise Failed(f"{why}: the agents could not score their variants; not started")
    s, zm = settings_from_flags(t, a), yaml.safe_load((t / KIT / "zero_models.yaml").read_text())
    # settings.yaml validation may have changed after prep: the windows every result is scored on, checked once (by the
    # task's own kit: a task made before 0.8.1 has no --windows and skips it)
    if "--windows" in ((t / KIT / "check_passport.py").read_text() if (t / KIT / "check_passport.py").exists() else ""):
        sh("python", f"{KIT}/check_passport.py", "--windows", cwd=t, env=in_env(env))
    metric = json.loads((t / "data/task.json").read_text()).get("metric") or "MASE"
    for f in FAMILIES:  # the branch goal names the task metric; tsf init wrote the goal before the passport existed
        c = t / "autohelix" / f / "config.yaml"
        if c.exists() and "{metric}" in c.read_text():
            c.write_text(c.read_text().replace("{metric}", metric))
    commit(t, f"Branch goals: the task metric, {metric}", "autohelix")
    off = {}
    for fam in zm.values():
        for n, e in fam.items():
            if why := task_settings.why_not(n, e, s):
                off.setdefault(why, []).append(n)
    for why, names in off.items():
        print(f"Not run, {why}: {', '.join(names)}", flush=True)
    fams = a.family or FAMILIES
    for f in list(fams):
        if all(task_settings.why_not(n, e, s) for n, e in zm[f].items()):  # nothing of it may run: no zero run, no branch
            print(f"{f}: every model of this family is ruled out (above); no zero run, no branch", flush=True)
            fams = [x for x in fams if x != f]
    if getattr(a, "zero_only", False):
        custom_zero_run(t, env)
        return [f for f in fams if not zero_run(t, env, f)]
    todo, failed = branches(t, env, a, fams, metric)
    for script, msg in (("pool.py", "Pool: every attempt blended"), ("dwabi_tsf.py", "D-wabi-TSF: median of the pretrained")):
        if (t / KIT / script).exists():  # pool/POOL.md, pool/dwabi_tsf.json; older tasks lack them
            try:
                sh("python", f"{KIT}/{script}", cwd=t, env=in_env(env))
                commit(t, msg, "pool", "recipes")
            except Failed as e:  # the branches' results stand without it
                print(f"{script}: {e}", flush=True)
    if todo and not getattr(a, "no_ensemble", False) and not a.family and ensemble_start(t, metric):
        todo.append(ENSEMBLE)  # after the pool, alone: it blends what the others made
        failed += [ENSEMBLE] if autohelix_run(t, env, ENSEMBLE, a) else []
    runs = branch_runs(t)
    for f in todo:  # a run whose every iteration lost its agent (not signed in, no quota) did nothing: say so
        last = (runs.get(f) or [None])[-1]
        if f not in failed and last and last["iterations"] and last["failed"] == last["iterations"]:
            print(f"{f}: every iteration's agent failed (signed in? quota?); see `autohelix view {last['id']}`")
            failed.append(f)
        if last and last["denied"]:
            print(f"{f}: the {DENIED} (see `tsf status`); nothing it did counts", flush=True)
    return failed


def free_start(t: Path, branch: str, metric: str) -> bool:
    """A free branch's folder and config, committed; False when it has nothing to start from. The folder is made once
    (a later `tsf train` goes on from its last accepted code, as the family branches): free_par/ from the best
    zero-run model of any family; forecast.py runs the kit with recipe.yaml beside it; custom_baseline_branch/ a copy
    of custom_baseline/ (which stays as it is: the bar). The config is written each time, its agent settings and time
    limits from a family's config (as `tsf init` wrote them from its flags)."""
    folder = t / FREE[branch]
    if branch == CUSTOM_BRANCH:
        if not folder.exists():
            copy(t / CUSTOM, folder)
    elif not folder.exists():
        zs = [r for r in families(t) if r["zero_best"] is not None]
        if not zs:
            return False
        z = min(zs, key=lambda r: r["zero_best"])
        folder.mkdir()
        shutil.copy(t / "zero" / z["family"] / "recipes" / f"{z['zero_model']}.yaml", folder / "recipe.yaml")
        shutil.copy(RECIPE / "free_forecast.py", folder / "forecast.py")
    start = ("Your folder starts as the best model of the zero run over all families, run through the kit "
             f"({FREE[branch]}/recipe.yaml). The family branches run beside or before you; their attempts and yours "
             "are blended after all of them (kit/pool.py).")
    if branch == CUSTOM_BRANCH:
        start = (f"Your folder starts as a copy of the custom baseline ({CUSTOM}/, scored in zero/{CUSTOM}/RESULTS.md; "
                 f"where it came from: {CUSTOM}/SOURCE.md): an existing solution the person wants improved, and the bar "
                 "every result of this task must beat. Improve it: keep what works, change or replace any part. The "
                 "family branches run beside you; their attempts and yours are blended after all of them (kit/pool.py).")
    (t / "autohelix" / branch).mkdir(exist_ok=True)
    (t / "autohelix" / branch / "config.yaml").write_text(render(
        RECIPE / "config.free.yaml.tmpl", start=start, branch=branch, folder=FREE[branch], metric=metric,
        **agent_settings(t)))
    set_agent(t, branch)
    commit(t, f"Free branch {branch}: its folder and config", FREE[branch], "autohelix")
    return True


def agent_settings(t: Path) -> dict:
    """The agent CLI, time limits and extra arguments of a family's config (as `tsf init` wrote them from its flags),
    for the configs written later (free and ensemble branches); model and effort: set_agent."""
    fc = yaml.safe_load(next((t / "autohelix" / f / "config.yaml") for f in FAMILIES
                             if (t / "autohelix" / f / "config.yaml").exists()).read_text())
    ag = fc["agent"]
    return {"agent": ag["cli"], "agent_timeout": str(ag["timeout"]),
            "pipeline_timeout": str(next(o["timeout"] for o in fc["observe"] if o["name"] == "pipeline")),
            "extra_args": f"  extra_args: {json.dumps(ag['extra_args'])}\n" if ag.get("extra_args") else ""}


def ensemble_base(t: Path):
    """The ensemble branch's start: of the pool's blend (pool/pool.json) and D-wabi-TSF's (pool/dwabi_tsf.json), the one with
    the better honest (leave-one-window-out) score; None without one."""
    out = []
    for name, js, rec in (("pool", "pool.json", "pool.yaml"), ("D-wabi-TSF", "dwabi_tsf.json", "dwabi_tsf.yaml")):
        try:
            p = json.loads((t / "pool" / js).read_text())
        except (OSError, ValueError):
            continue
        if p.get("honest_score") is not None and (t / "recipes" / rec).exists():
            out.append({"name": name, "honest": p["honest_score"], "in_sample": p["in_sample_score"],
                        "recipe": t / "recipes" / rec, "members": len(p["members"])})
    return min(out, key=lambda b: b["honest"]) if out else None


def ensemble_start(t: Path, metric: str) -> bool:
    """recipes/ensemble.yaml from the better blend and the branch's config, committed; False without a blend. Written
    at each `tsf train`: the pool is rebuilt then (its members too), and the start follows it."""
    b = ensemble_base(t)
    if b is None:
        print(f"{ENSEMBLE}: no blend with an honest score to start from (pool/POOL.md, pool/dwabi_tsf.json); not run",
              flush=True)
        return False
    (t / "recipes" / f"{ENSEMBLE}.yaml").write_text(b["recipe"].read_text())
    start = (f"Your recipe starts as {b['name']}'s blend (recipes/{b['recipe'].name}; pool/POOL.md, pool/dwabi_tsf.json): "
             f"{metric} {b['honest']} leaving one window out, {b['in_sample']} on the validation windows its weights "
             "were fit on (optimistic; your gate compares with this one).")
    (t / "autohelix" / ENSEMBLE).mkdir(exist_ok=True)
    (t / "autohelix" / ENSEMBLE / "config.yaml").write_text(render(
        RECIPE / "config.ensemble.yaml.tmpl", start=start, metric=metric, **agent_settings(t)))
    set_agent(t, ENSEMBLE)
    commit(t, f"Ensemble branch: starts from {b['name']}", "recipes", "autohelix")
    return True


def zero_best(t: Path, family: str):
    """The best model of the family's zero run, or None (not run yet, or no model scored)."""
    try:
        return json.loads((t / "zero" / family / "results.json").read_text()).get("best")
    except (OSError, ValueError):
        return None


def zero_progress(t: Path, family: str):
    """How far the family's unfinished zero run got ("k of n models done", kit/zero_run.py progress.json), or None."""
    try:
        p = json.loads((t / "zero" / family / "progress.json").read_text())
        return f"{p['done']} of {p['of']} models done"
    except (OSError, ValueError, KeyError):
        return None


def settings_from_flags(t: Path, a) -> dict:
    """settings.yaml updated by this command's flags (a flag not given keeps the task's earlier choice); committed,
    since AutoHelix runs refuse uncommitted changes."""
    migrate_agents(t)
    s = task_settings.load(t)
    new = dict(s)
    if getattr(a, "allow_noncommercial", False):
        new["allow_noncommercial"] = True
    if getattr(a, "allow_slow", False):
        new["allow_slow"] = True
    if getattr(a, "exclude", None):
        new["exclude"] = sorted(set(new.get("exclude") or []) | {x for e in a.exclude for x in e.split(",") if x})
    if getattr(a, "cores", None):
        new["cores"] = int(a.cores)
    if getattr(a, "target_score", None) is not None:
        new["target_score"] = float(a.target_score)
    if getattr(a, "foundation_context", None):
        new["foundation_context"] = a.foundation_context
    if new != s or not (t / "settings.yaml").exists():
        task_settings.save(t, new)
        commit(t, "Settings: " + ", ".join(f"{k}={v}" for k, v in new.items() if v != s.get(k)) or "Settings",
               "settings.yaml")
    return new


def zero_run(t: Path, env: Path, f: str, lock=None) -> bool:
    """The family's zero run unless it is done (no agent, deterministic; once per family: it would overwrite a landed
    recipe), committed under `lock`; True when it scored a model, so that a branch can start from it."""
    if not zero_best(t, f):  # a zero run that scored no model is not done: it runs again
        sh("python", f"{KIT}/zero_run.py", f, cwd=t, env=in_env(env))
        with lock or contextlib.nullcontext():
            commit(t, f"Zero run: {f}", "zero", "recipes")
        if not zero_best(t, f):  # a branch would start from an unscored recipe and its gate has nothing to compare
            print(f"{f}: no model of the zero run was scored (see zero/{f}/RESULTS.md); no branch for it", flush=True)
            return False
    return True


def custom_zero_run(t: Path, env: Path, lock=None) -> bool:
    """The custom baseline's zero run (kit/zero_run.py --custom: custom_baseline/forecast.py on the validation windows,
    zero/custom_baseline/) unless it is done, committed under `lock`; True when it scored, so that its branch can start.
    A custom baseline that fails is reported and left out: the task trains without it."""
    if not (t / CUSTOM / "forecast.py").exists():
        return False
    if not zero_best(t, CUSTOM):
        sh("python", f"{KIT}/zero_run.py", "--custom", cwd=t, env=in_env(env))
        with lock or contextlib.nullcontext():
            commit(t, "Zero run: custom baseline", "zero")
        if not zero_best(t, CUSTOM):
            print(f"custom baseline: not scored (see zero/{CUSTOM}/RESULTS.md); no {CUSTOM_BRANCH}", flush=True)
            return False
    return True


def branches(t: Path, env: Path, a, fams: list, metric: str):
    """The zero runs one after another, and each family's branch as soon as its zero run is done, so a slow zero run
    holds back no other family's branch; free-par once every zero run is done (it starts from the best of them all);
    with a custom baseline, its zero run first and its branch (custom-baseline-branch) right after it.
    The branches go one at a time, or all at once with --parallel (each logged to .tsf/<branch>.log). Every run lands
    manually and its accepted code is merged as soon as it ends: zero runs commit meanwhile, so an automatic landing's
    fast-forward could be refused. Commits, merges and run starts share one lock, as AutoHelix refuses to start on a
    checkout with staged files. Returns (the branches run, the failed ones, unscored families included)."""
    from concurrent.futures import ThreadPoolExecutor

    lock, ready, zero = threading.Lock(), queue.Queue(), {"unscored": [], "error": None}
    held = []  # branches ready to start, held back while this thread's next commit comes at once

    def release():
        """AutoHelix refuses a run whose checkout moved between the run's start and its baseline, a gap the lock does not
        cover: so a branch starts only once the commits that follow at once are made (the free branches' folders and
        configs), or before a zero run that has to compute (minutes before its commit)."""
        while held:
            ready.put(held.pop(0))

    def zeros():
        try:
            if custom_zero_run(t, env, lock) and not getattr(a, "no_custom", False) and not a.family:
                with lock:  # --family: only those families
                    custom = free_start(t, CUSTOM_BRANCH, metric)
                if custom:
                    held.append(CUSTOM_BRANCH)  # first: its zero run is one forecast, not a family's every model
            for f in fams:
                if not zero_best(t, f):
                    release()
                if zero_run(t, env, f, lock):
                    held.append(f)
                else:
                    zero["unscored"].append(f)
            if len(zero["unscored"]) < len(fams) and not getattr(a, "no_free", False) and not a.family:
                with lock:  # --family: only those families
                    free = free_start(t, "free-par", metric)
                if free:
                    held.append("free-par")
        except BaseException as e:  # noqa: BLE001 -- raised in the caller, once the branches started so far have ended
            zero["error"] = e
        finally:
            release()
            ready.put(None)

    parallel = getattr(a, "parallel", False)

    def one(f):
        run = {}
        with open(t / ".tsf" / f"{f}.log", "w") if parallel else contextlib.nullcontext() as log:
            rc = autohelix_run(t, env, f, a, land_manual=True, log=log, lock=lock, run=run)
        with lock:  # a failed run may still have accepted steps
            return merge_run(t, f, run.get("dir")) or rc

    zt = threading.Thread(target=zeros, daemon=True)
    zt.start()
    todo, rcs = [], {}
    with ThreadPoolExecutor(len(fams) + len(FREE) if parallel else 1) as ex:  # else one at a time, in the order ready
        while (f := ready.get()) is not None:
            print(f"{f}: branch {'starts' if parallel else 'queued'}"
                  + (f" (log: .tsf/{f}.log)" if parallel else ""), flush=True)
            todo.append(f)
            rcs[f] = ex.submit(one, f)
    zt.join()
    failed = zero["unscored"] + [f for f in todo if rcs[f].result()]
    if zero["error"]:
        raise zero["error"]
    return todo, failed


def merge_run(t: Path, f: str, rd) -> int:
    """A manually landing run's accepted code (refs/autohelix/<run>) merged into the task's branch; 0, or 1 when the
    merge failed (each branch edits only its own recipe, so it should not)."""
    ref = f"refs/autohelix/{rd.name}" if rd else None
    if ref is None or subprocess.run([*GIT, "-C", str(t), "rev-parse", "-q", "--verify", ref],
                                     capture_output=True, check=False).returncode:
        return 0  # no run, or no accepted code
    if subprocess.run([*GIT, "-C", str(t), "merge", "--no-edit", "-q", ref], capture_output=True, check=False).returncode:
        subprocess.run([*GIT, "-C", str(t), "merge", "--abort"], check=False)
        print(f"{f}: its accepted code ({ref}) did not merge cleanly; merge it by hand", flush=True)
        return 1
    return 0


def cmd_batch(a):
    """Every task under ROOT that has data/ and no report yet: train, then report; one at a time (memory), a failed
    task does not stop the others. Tasks still at prep are listed, not prepared: prep needs the person's answers."""
    root = Path(a.dir).resolve()
    tasks = entry.find_tasks(root)
    if not tasks:
        sys.exit(f"no task folders under {root} (make them with `tsf init` and `tsf prep`)")
    env, rows = ensure_env(), []
    for t in tasks:
        name = str(t.relative_to(root)) if t != root else t.name
        if (t / "champion/score.json").exists():
            rows.append((name, "skipped: already reported (tsf train + tsf report it by hand to go on)"))
            continue
        if not (t / "data/task.json").exists():
            rows.append((name, "skipped: not prepared (tsf prep)"))
            continue
        print(f"\n=== {name}", flush=True)
        note = ""
        try:
            failed = train(t, env, a)
            try:
                with task_lock(t, "report"):  # a `tsf errors` started earlier on this task may hold it
                    report(t)
            except NotAccepted:
                note = errors_after_report(t, a)
                raise
            note = errors_after_report(t, a)
            s = json.loads((t / "champion/score.json").read_text())
            rows.append((name, f"{s['metric']} {s['valid_score']} ({s['family']})"
                         + (f"; failed branches: {', '.join(failed)}" if failed else "") + f"; {one_cell(note)}"))
        except (Failed, SystemExit) as e:
            rows.append((name, f"FAILED: {e}" + (f"; {one_cell(note)}" if note else "")))
    print("\n| task | result |\n|---|---|\n" + "\n".join(f"| {n} | {r} |" for n, r in rows))
    sys.exit(1 if any(r.startswith("FAILED") for _, r in rows) else 0)


def one_cell(text: str) -> str:
    """Text as one Markdown table cell: one line, no column bars."""
    return " ".join(text.split()).replace("|", "\\|")


# ---- reading the results


def branch_runs(t: Path) -> dict:
    """config name -> its runs (oldest first). Per run: iterations and accepted (the baseline not counted), score =
    valid_score of the last accepted iteration (the baseline's when none was accepted), tip = that iteration's number,
    noise = its noise-check verdict (validate.py), failed = iterations whose agent failed (no change was tried)."""
    out = {}
    for rd in sorted((t / ".autohelix/runs").glob("*/run.json")):
        run, d = json.loads(rd.read_text()), rd.parent
        hist = [json.loads(x) for x in (d / "history.jsonl").read_text().splitlines() if x.strip()] \
            if (d / "history.jsonl").exists() else []
        acc = [h for h in hist if h.get("accepted") and (h.get("metrics") or {}).get("valid_score") is not None]
        tip = acc[-1] if acc else None
        noise, vr = None, None
        if tip and tip.get("iteration"):
            vr = d / "iterations" / f"{tip['iteration']:03d}" / "observe/pipeline/output/valid_results.json"
            try:
                noise = (json.loads(vr.read_text()).get("noise_check") or {}).get("verdict")
            except (OSError, ValueError):
                pass
        out.setdefault(Path(run["config_path"]).parent.name, []).append(
            {"id": run["id"], "iterations": max(0, len(hist) - 1),
             "accepted": sum(1 for h in hist if h.get("accepted") and h.get("iteration")),
             "failed": sum(1 for h in hist if h.get("agent_error") or "agent failed" in (h.get("reason") or "")),
             "denied": sum(map(denied, d.glob("iterations/*/agent.log"))),
             "score": tip["metrics"]["valid_score"] if tip else None, "tip": tip.get("iteration") if tip else None,
             "noise": noise, "results": vr, "created_at": run["created_at"]})
    return {k: sorted(v, key=lambda r: r["created_at"]) for k, v in out.items()}


def families(t: Path) -> list:
    """Per family: the zero run's best, the branch runs, and the family's result: the branch's recipe when the branch
    improved on the zero run, else the zero run's best model (the branch then ran idle). The metric gate keeps a branch
    from getting worse than its start; older runs without it are covered by taking the better of the two here."""
    runs, rows = branch_runs(t), []
    for f in FAMILIES:
        zp = t / "zero" / f / "results.json"
        z = json.loads(zp.read_text()) if zp.exists() else None
        zmodel = (z or {}).get("best")
        zbest = next((m["score"] for m in (z or {}).get("models", []) if m["model"] == zmodel), None)
        rs = runs.get(f, [])
        tipped = [x for x in rs if x["tip"] and x["score"] is not None]  # a later idle run must not hide an earlier tip
        last = min(tipped, key=lambda x: x["score"]) if tipped else (rs[-1] if rs else None)
        bscore = last["score"] if last else None
        row = {"family": f, "zero": z, "zero_model": zmodel, "zero_best": zbest, "runs": rs, "branch_score": bscore,
               "iterations": sum(x["iterations"] for x in rs), "accepted": sum(x["accepted"] for x in rs),
               "failed": sum(x["failed"] for x in rs), "denied": sum(x["denied"] for x in rs)}
        if bscore is not None and last["tip"] and (zbest is None or bscore < zbest):
            row.update(score=bscore, source="branch", recipe=t / "recipes" / f"{f}.yaml",
                       where=f"branch run {last['id']}, iteration {last['tip']}",
                       noise=last["noise"], results=last["results"])
        elif zbest is not None:
            row.update(score=zbest, source="zero", recipe=t / "zero" / f / "recipes" / f"{zmodel}.yaml",
                       where=f"zero run, model {zmodel}", noise=None, results=t / "zero" / f / "runs" / f"{zmodel}.json")
        else:
            row.update(score=None, source=None, recipe=None, where="", noise=None, results=None)
        rows.append(row)
    return rows


def free_rows(t: Path) -> list:
    """Per free branch that ran: its runs and, once it accepted a step, its result (score of its best accepted step,
    its folder as the forecasting code). Without an accepted step no score: free-par's start is a zero-run model
    (already a family's result)."""
    runs, rows = branch_runs(t), []
    for b, folder in FREE.items():
        rs = runs.get(b, [])
        if not rs:
            continue
        tipped = [x for x in rs if x["tip"] and x["score"] is not None]
        last = min(tipped, key=lambda x: x["score"]) if tipped else None
        row = {"family": b, "zero": None, "zero_model": None, "zero_best": None, "runs": rs,
               "branch_score": last["score"] if last else None, "iterations": sum(x["iterations"] for x in rs),
               "accepted": sum(x["accepted"] for x in rs), "failed": sum(x["failed"] for x in rs),
               "denied": sum(x["denied"] for x in rs), "score": None, "source": None, "recipe": None, "where": "",
               "noise": None, "results": None}
        if last and (t / folder / "forecast.py").exists():
            row.update(score=last["score"], source="free", folder=t / folder, noise=last["noise"],
                       results=last["results"], where=f"free branch {b}, run {last['id']}, iteration {last['tip']}")
        rows.append(row)
    return rows


def baselines(rows: list) -> dict:
    """The simple baselines (validate.py) the zero run scored on the validation windows: name -> score."""
    z = next((r["zero"] for r in rows if r.get("zero")), {})
    return {k: v for k, v in (z.get("simple_baselines") or {}).items() if k != "metric" and v is not None}


def vs_base(score, base) -> str:
    """How far a score is below the best simple baseline (lower is better), as the tables show it."""
    if score is None or not base:
        return ""
    return f"{1 - score / base:.1%} better" if score < base else f"{score / base - 1:.1%} WORSE"


def branch_note(r: dict) -> str:
    """One line on what the family's branch did, so an idle branch is never mistaken for a working one."""
    if not r["runs"]:
        return "no branch run"
    n, k, fl = r["iterations"], r["accepted"], r["failed"]
    s = f"{n} iterations, {k} accepted" + (f", {fl} with a failed agent (no change tried)" if fl else "")
    if r["denied"]:
        s += f"; {r['denied']} where the {DENIED} (its edits were refused)"
    if r["source"] in ("branch", "free", ENSEMBLE):
        gain = (f", {1 - r['score'] / r['zero_best']:.1%} better than the zero run" if r["zero_best"] else "")
        within = r["noise"] and r["noise"].startswith("within noise")
        return s + gain + ("; the last accepted step is within noise: it may be chance on these windows" if within else "")
    return s + "; idle: no iteration improved on " + ("its start" if r["family"] in (*FREE, ENSEMBLE) else "the zero run")


def cmd_status(a):
    where = Path(a.dir).resolve()
    jobs = [x for x in (job_line(where, c) for c in LONG) if x]
    if jobs and not entry.is_task(where):  # a folder of tasks: `tsf batch` runs here
        print("\n".join(jobs))
        return
    t = task(a.dir)
    if jobs:
        print("\n".join(jobs))
    data = "ready" if (t / "data/task.json").exists() else "not built"
    print(f"{t}\nprep.py: {'written' if prep_written(t) else 'stub'}; data/: {data}")
    print(windows_line(t))
    if kl := known_lines(t):
        print("\n".join(kl))
    for p in branch_runs(t).get("prep", []):
        print(f"  prep run {p['id']}: {p['iterations']} iterations")
    for r in families(t):
        z = f"zero best {r['zero']['best']} {r['zero_best']}" if r["zero"] else "zero run not done" + (
            f" ({p})" if (p := zero_progress(t, r["family"])) else "")
        print(f"  {r['family']}: {z}; branch: {branch_note(r)}" + (f"; now {r['score']} from the {r['where']}"
                                                                     if r["score"] is not None else ""))
    for r in free_rows(t) + [x for x in [ensemble_row(t)] if x]:
        print(f"  {r['family']}: {branch_note(r)}" + (f"; now {r['score']}" if r["score"] is not None else ""))
    if (t / CUSTOM / "forecast.py").exists():
        cb = custom_row(t)
        print(f"  custom baseline ({CUSTOM}/, a bar): " + (
            f"{cb['score']}" + (f"; {cb['reproduction']}" if cb["reproduction"] else "") if cb
            else f"not scored (zero/{CUSTOM}/RESULTS.md, once `tsf train` ran)"))
    if bases := baselines(families(t)):
        name = min(bases, key=bases.get)
        print(f"  best simple baseline (a bar; the champion only when nothing beats it): {name} {bases[name]}")
    if stale := stale_analysis(t):
        print(stale)
    print("live view of the runs: `autohelix view` in the task folder (from the shared environment)")


def stale_analysis(t: Path):
    """RESULT.md's "running" line of the error analysis, left by a step that died without putting the task back
    (kill -9, out of memory, a restart): its lock died with it. None when it runs, or when the line is not that."""
    from tsfactory import errors

    lines = (t / "RESULT.md").read_text().splitlines() if (t / "RESULT.md").exists() else []
    if not (lines and lines[-1].startswith(f"{errors.LINE_START} running")):
        return None
    if holder(t):
        return None
    return (f"error analysis: RESULT.md says it is running, but no tsf command holds the task: it stopped without "
            f"putting the task back (kill -9, out of memory, a restart); run `tsf errors {t}` again")


def known_lines(t: Path) -> list:
    """One plain line per known column: what each validation window gets for its horizon (validate.py), so the
    hand-off shows the consequence of the prep stage's kind and source. Empty before data/task.json exists."""
    p = t / "data/task.json"
    if not p.exists():
        return []
    m = json.loads(p.read_text())
    kind, src, s = m.get("known_dynamic_kind") or {}, m.get("known_forecast_source") or {}, m.get("seasonality") or 1
    say = {"deterministic": "deterministic -> its actual future",
           "as_of": "as_of -> its value at the cut, held flat over the horizon"}
    fc = {"naive": f"its seasonal-naive forecast from the cut (the last {s} steps repeated), the lower bound of a "
                   f"real forecast",
          "archive": "its latest past forecast issued by the cut (data/vintages.csv), else seasonal-naive",
          "actual": "its actual future (the best case: scores are optimistic)"}
    rows = [f"  {c}: " + (f"forecast, source {src.get(c, 'naive')} -> {fc.get(src.get(c, 'naive'), '?')}"
                          if kind.get(c) == "forecast" else say.get(kind.get(c), f"{kind.get(c)} -> ?"))
            for c in m.get("known_dynamic_columns") or []]
    return ["known columns (what each validation window gets for the horizon):"] + rows if rows else [
        "known columns: none"]


def windows_line(t: Path) -> str:
    """Where the validation windows lie (kit/validation_windows.py in the shared environment), one line per set; a
    shortfall of history is said there. Empty before the data or the environment exist (status builds nothing)."""
    env = env_dir()
    if not ((t / "data/task.json").exists() and (env / ".ready").exists() and (t / KIT / "validation_windows.py").exists()):
        return "validation windows: shown once data/ and the environment exist"
    r = subprocess.run([env / "bin/python", f"{KIT}/validation_windows.py"], cwd=t, capture_output=True, text=True,
                       check=False)
    return "\n".join(f"validation windows, {x}" for x in (r.stdout or r.stderr).strip().splitlines())


def plan_of(results) -> tuple | None:
    """The validation windows a score was computed on (validate.py's valid_results.json), None when not recorded."""
    try:
        p = json.loads(Path(results).read_text()).get("window_plan")
    except (OSError, ValueError, TypeError):
        return None
    return (tuple(p["cuts"]), tuple(p["weights"] or ())) if p else None


def cmd_report(a):
    t = task(a.dir)
    with task_lock(t, "report") as lk:  # held until the analysis's job has it (errors_after_report)
        try:
            print(report(t))
        except NotAccepted:  # the error analysis runs then too: where the models err matters most
            errors_after_report(t, a, lk)
            raise
        errors_after_report(t, a, lk)


def errors_after_report(t: Path, a, held=None):
    """The error-analysis step after `tsf report` (errors.run): in the background (it takes as long as its agents), or
    here with --foreground (`tsf batch` runs it here too). A failed step does not change the report's result. Returns
    how it went, in a few words (tsf batch's table)."""
    from tsfactory import errors

    try:
        if errors.plan(t) is None:  # switched off; or why not (Failed), here before the background
            return "error analysis: switched off"
        parallel = getattr(a, "parallel", False)
        if getattr(a, "foreground", True):
            if held:  # the report's lock: the step takes its own
                fcntl.flock(held, fcntl.LOCK_UN)
            got = {}
            errors.run(t, ensure_env(), parallel=parallel, out=got)
            return f"error analysis: {got['analysed']} of {got['champions']} champions analysed"
        start_background(argparse.Namespace(command="errors", dir=a.dir), t,
                         ["errors", a.dir] + (["--parallel"] if parallel else []), held)
        return f"error analysis: in the background (`tsf status {a.dir}`)"
    except Failed as e:
        print(f"tsf errors: {e}", file=sys.stderr, flush=True)
        return f"error analysis failed ({e})"
    except Exception as e:  # noqa: BLE001 -- a bug in the step: shown in full, and the report (and tsf batch) go on
        print(f"tsf errors failed on {t}:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        return f"error analysis failed (a bug, see above: {type(e).__name__}: {e})"


def cmd_errors(a):
    from tsfactory import errors

    errors.run(task(a.dir), ensure_env(), parallel=a.parallel)


def classes(v) -> set:
    """Every model class named in a recipe (ensembles name several)."""
    if isinstance(v, dict):
        return ({v["class"]} if isinstance(v.get("class"), str) else set()).union(*map(classes, v.values()))
    return set().union(*map(classes, v)) if isinstance(v, list) else set()


def ensemble_row(t: Path):
    """The ensemble branch as a result row, None when there is neither a start nor a run: once it accepted a step, its
    best step's score (recipes/ensemble.yaml; started from weights fit on the validation windows, so optimistic);
    otherwise its start (ensemble_base), scored by its honest (leave-one-window-out) score."""
    b, rs = ensemble_base(t), branch_runs(t).get(ENSEMBLE, [])
    if b is None and not rs:
        return None
    tipped = [x for x in rs if x["tip"] and x["score"] is not None]
    last = min(tipped, key=lambda x: x["score"]) if tipped else None
    row = {"family": ENSEMBLE, "zero": None, "zero_model": None, "zero_best": None, "runs": rs,
           "branch_score": last["score"] if last else None, "iterations": sum(x["iterations"] for x in rs),
           "accepted": sum(x["accepted"] for x in rs), "failed": sum(x["failed"] for x in rs),
           "denied": sum(x["denied"] for x in rs), "score": None, "source": None, "recipe": None, "where": "",
           "noise": None, "results": None}
    if last and (t / "recipes" / f"{ENSEMBLE}.yaml").exists():
        row.update(score=last["score"], source=ENSEMBLE, recipe=t / "recipes" / f"{ENSEMBLE}.yaml", noise=last["noise"],
                   results=last["results"], where=(f"ensemble branch, run {last['id']}, iteration {last['tip']} (its "
                                                   "start's weights were fit on the validation windows: optimistic)"))
    elif b:
        row.update(score=b["honest"], source="pool", recipe=b["recipe"], in_sample=b["in_sample"],
                   where=(f"{b['name']}: a blend of {b['members']} forecasts (pool/), scored leaving one window out; "
                          f"in-sample {b['in_sample']}"))
    return row


def recipe_yaml(p: Path):
    """A YAML file of champion/ (a recipe, or anything a free branch wrote), or None when it does not parse."""
    try:
        return yaml.safe_load(p.read_text())
    except (OSError, ValueError, yaml.YAMLError):
        return None


def free_urls(t: Path) -> list:
    """Every http(s) address in the free branches' folders and the custom baseline's: outside data a person checks for
    leakage (not in a kit/ copied in with an earlier task's champion: the tool's own docs)."""
    found = set()
    for folder in (*FREE.values(), CUSTOM):
        for p in (t / folder).rglob("*"):
            if p.is_file() and p.stat().st_size < 2_000_000 and "kit" not in p.relative_to(t / folder).parts:
                found |= set(re.findall(r"https?://[^\s'\"<>)\]}`]+", p.read_text(errors="ignore")))
    return sorted(found)


def custom_row(t: Path):
    """The custom baseline (custom_baseline/, scored in zero/custom_baseline/) as a row, None when there is none or
    it was not scored: a bar every result must beat, and the champion when none does (with the simple baselines)."""
    zp = t / "zero" / CUSTOM / "results.json"
    z = json.loads(zp.read_text()) if zp.exists() else {}
    score = next((m["score"] for m in z.get("models", []) if m["model"] == z.get("best")), None)
    if score is None or not (t / CUSTOM / "forecast.py").exists():
        return None
    return {"family": "custom baseline", "zero": None, "zero_model": None, "zero_best": None, "runs": [],
            "branch_score": None, "iterations": 0, "accepted": 0, "failed": 0, "denied": 0, "score": score,
            "source": "custom", "folder": t / CUSTOM, "noise": None, "reproduction": z.get("reproduction"),
            "results": t / "zero" / CUSTOM / "runs" / f"{CUSTOM}.json", "where": f"custom baseline ({CUSTOM}/)"}


def baseline_champion(ch: Path, t: Path, name: str):
    """champion/ as the simple baseline `name`'s forecast (kit/baseline_forecast.py with kit/baselines.py beside it):
    what `tsf forecast` delivers when no result beats it."""
    ch.mkdir()
    (ch / "forecast.py").write_text((RECIPE / "baseline_forecast.py").read_text().replace(
        'NAME = "seasonal_naive"', f"NAME = {json.dumps(name)}"))
    shutil.copy(t / KIT / "baselines.py" if (t / KIT / "baselines.py").exists() else RECIPE / "baselines.py",
                ch / "baselines.py")


def report(t: Path) -> str:
    """RESULT.md and champion/. The champion is the result with the lowest score; it is accepted only if it beats the
    best simple baseline and the custom baseline (when there is one). Otherwise nothing better was found: champion/ is
    the better of those two (so `tsf forecast` delivers it), and the report says so and fails."""
    from tsfactory import errors

    errors.died(t)  # an error analysis that died half way: its files back before the report writes anything
    rows = families(t)
    scored = [r for r in rows if r["score"] is not None]
    if not scored:
        raise Failed(f"{t}: nothing scored yet: run `tsf train`")
    ens, cb = ensemble_row(t), custom_row(t)
    rows += free_rows(t) + ([ens] if ens else [])
    plans = {}  # windows -> the results scored on them: scores on other windows are not comparable
    for r in rows + ([cb] if cb else []):
        if r["score"] is not None and r.get("results") and (p := plan_of(r["results"])):
            plans.setdefault(p, []).append(f"{r['family']} ({r['where']})")
    if len(plans) > 1:
        raise Failed(f"{t}: the results were scored on different validation windows (settings.yaml validation changed "
                     "after some of them): " + "; ".join(f"{len(p[0])} windows from {p[0][0][:10]}: {', '.join(v)}"
                                                         for p, v in plans.items())
                     + ". A champion needs one set of windows: set settings.yaml validation back to the one the results "
                     "were scored on, or start a new task (`tsf init`) with the new windows")
    top = min((r for r in rows if r["score"] is not None), key=lambda r: r["score"])  # the best result
    z = next((r["zero"] for r in scored if r["zero"]), {})
    metric = z.get("metric", "MASE")
    bases = baselines(scored)
    base_name = min(bases, key=bases.get) if bases else None
    simple = {"family": base_name, "source": "simple baseline", "score": bases[base_name], "results": None,
              "where": f"simple baseline {base_name}", "runs": [], "denied": 0} if base_name else None
    bar = min([x for x in (simple, cb) if x], key=lambda x: x["score"], default=None)  # what a result must beat
    beats = bar is None or top["score"] < bar["score"]
    best = top if beats else bar  # the champion: nothing better than the bar found, the bar itself
    ch = t / "champion"
    shutil.rmtree(ch, ignore_errors=True)
    if best["source"] in ("free", "custom"):  # a folder: its own forecast.py (finds the task's kit/), recipe, code
        copy(best["folder"], ch)
    elif best["source"] == "simple baseline":
        baseline_champion(ch, t, base_name)
    else:
        ch.mkdir()
        rec = yaml.safe_load(Path(best["recipe"]).read_text())
        if "blend" in rec:  # its members beside it, so that champion/ runs on its own
            (ch / "members").mkdir()
            for m in rec["blend"]:
                k = "script" if "script" in m else "recipe"
                src = Path(best["recipe"]).parent / m[k]
                if k == "script":  # a free-par attempt's folder (pool/members/<name>/forecast.py): the whole folder
                    copy(src.parent, ch / "members" / src.parent.name)
                    m[k] = f"members/{src.parent.name}/{src.name}"
                else:
                    shutil.copy(src, ch / "members" / src.name)
                    m[k] = f"members/{src.name}"
            (ch / "recipe.yaml").write_text(yaml.safe_dump(rec, sort_keys=False))
        else:
            shutil.copy(best["recipe"], ch / "recipe.yaml")
        for f in ("forecast.py", "metrics.py", "stages", "settings.py", "foundation_models.py"):  # with recipe.yaml:
            if (t / KIT / f).exists():  # run from the task folder, as RECIPE=champion/recipe.yaml python
                # champion/forecast.py WINDOW_DIR
                copy(t / KIT / f, ch / f)  # (settings.py: not in tasks made before it)
    (ch / "score.json").write_text(json.dumps({
        "family": best["family"], "metric": metric, "valid_score": best.get("in_sample", best["score"]),
        "honest_score": best["score"] if best["source"] == "pool" else None, "source": best["source"],
        "from": best["where"], "best_simple_baseline": {base_name: bases[base_name]} if base_name else None,
        "beats_best_simple_baseline": base_name is None or top["score"] < bases[base_name],
        "custom_baseline": cb["score"] if cb else None, "accepted": beats, "best_result": None if beats else {
            "family": top["family"], "score": top["score"], "from": top["where"]},
        "script": "champion/forecast.py" if best["source"] in ("free", "custom", "simple baseline") else None},
        indent=2) + "\n")
    md = [f"# Result: {json.loads((t / 'data/task.json').read_text()).get('task_name', t.name)}", ""]
    if any(r["denied"] for r in rows):
        md += [f"WARNING: in some branch runs the {DENIED}, so they could not try anything (see the table and "
               ".tsf/train.log); on Linux check that bubblewrap and socat are installed, then train again.", ""]
    if not beats:
        what = "the custom baseline" if bar is cb else f"the best simple baseline, {base_name}"
        md += [f"NOT ACCEPTED: nothing better was found. No result beats {what} ({metric} {bar['score']}); the best "
               f"result, the {top['where']}, scores {top['score']}. champion/ is {what}"
               + (f" ({CUSTOM}/)" if bar is cb else "'s forecast") + ", so `tsf forecast` delivers it. Rework the task "
               "(data, covariates, passport) before training again.", ""]
    label = "the custom baseline" if best is cb else f"{best['family']} " + (
        "simple baseline" if best is simple else "branch" if best["family"] in (*FREE, ENSEMBLE) else "family")
    md += [(f"Champion: {label}, {metric} {best['score']} on the validation windows (lower is better), from the "
            f"{best['where']}. "
            + ("Code: champion/ (its forecast.py, as `python champion/forecast.py WINDOW_DIR` from the task folder)"
               if best["source"] in ("free", "custom", "simple baseline") else "Recipe: champion/recipe.yaml")
            + "; `tsf reproduce` reruns it."), ""]
    if cb:  # the ladder: what the custom baseline adds to the simple baselines, and the factory to the custom baseline
        md += [(f"Ladder ({metric}): best simple baseline {base_name} {bases.get(base_name)} -> custom baseline "
                f"{cb['score']} ({vs_base(cb['score'], bases.get(base_name)) or 'no simple baseline'}) -> best result "
                f"{top['score']} ({vs_base(top['score'], cb['score'])} than the custom baseline)."
                + (f" Custom baseline: {cb['reproduction']}." if cb["reproduction"] else "")), ""]
    if urls := free_urls(t):
        md += [("Web addresses in the free branches' and the custom baseline's code (outside data is allowed only if it "
                "was known before the history ends; check each): " + ", ".join(urls)), ""]
    try:  # shown, never gated: a score can improve while the forecast drifts low (MAPE rewards that) or high
        bias = json.loads(Path(best["results"]).read_text()).get("bias")
    except (OSError, TypeError, ValueError):
        bias = None
    if bias is not None:
        md += [f"Bias of the champion on the validation windows: {bias:+.1%} (forecast minus actual, of the actual "
               f"level; {'it forecasts low' if bias < -0.02 else 'it forecasts high' if bias > 0.02 else 'about even'}).",
               ""]
    if base_name:
        md += [f"Best simple baseline: {base_name} {bases[base_name]}"
               + (f"; the champion is {1 - best['score'] / bases[base_name]:.1%} better." if beats and bases[base_name]
                  else "."),
               "Simple baselines: " + ", ".join(f"{k} {v}" for k, v in bases.items()), ""]
    zm = yaml.safe_load((t / KIT / "zero_models.yaml").read_text())
    lic = {e["model"]["class"]: e["license"] for fam in zm.values() for e in fam.values() if e.get("license")}
    used = sorted(set().union(*map(classes, map(recipe_yaml, ch.rglob("*.yaml")))) & set(lic))
    if used:
        md += ["Pretrained weights in the champion: " + ", ".join(f"{c} ({lic[c]})" for c in used)
               + ("; NOT a permissive licence: check before commercial use" if any(lic[c] not in PERMISSIVE
                                                                                  for c in used) else ""), ""]
    bb = bases.get(base_name)
    md += [f"| family | zero run best | {metric} | branch {metric} | result from | vs best simple baseline | branch |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['family']} | {r['zero_model'] or ''} | {r['zero_best'] or ''} | "
                  f"{r['branch_score'] if r['branch_score'] is not None else ''} | {r['source'] or ''} | "
                  f"{vs_base(r['score'], bb)} | {branch_note(r)} |")
    if cb:
        md.append(f"| custom baseline | {CUSTOM}/ | {cb['score']} |  | custom | {vs_base(cb['score'], bb)} | a bar "
                  "every result must beat; the champion when none does |")
    if base_name:  # a bar, not a candidate: the champion only when no result beats it
        md.append(f"| simple baseline | {base_name} | {bb} |  | baseline |  | a bar every result must beat; "
                  "the champion only when none does |")
    if (t / "pool/pool.json").exists():
        p = json.loads((t / "pool/pool.json").read_text())
        md += ["", f"Pool (every attempt blended, pool/POOL.md): {metric} "
               + (f"{p['honest_score']} leaving one window out, " if p.get("honest_score") is not None
                  else "no honest score (one validation window), ")
               + f"{p['in_sample_score']} in-sample (optimistic); best single attempt {p['best_single']['score']}."]
    if (t / "pool/dwabi_tsf.json").exists():
        d = json.loads((t / "pool/dwabi_tsf.json").read_text())
        md += ["", "D-wabi-TSF (weighted median of the pretrained models, pool/dwabi_tsf.json): " + (
            f"{metric} {d['honest_score']} leaving one window out, {d['in_sample_score']} in-sample."
            if d.get("honest_score") is not None else d.get("note") or "no honest score (one validation window).")]
    fz = next((r["zero"] for r in rows if r["family"] == "foundation" and r.get("zero")), None)
    if ctx := [m for m in (fz or {}).get("models", []) if m.get("context")]:  # zero_run.context_for
        md += ["", "Context of the pretrained models in the zero run (how much history each sees; settings.yaml "
               "foundation_context):"] + [f"- {m['model']}: context {m['context']}, because {m['context_why']}"
                                         for m in ctx]
    (t / "RESULT.md").write_text("\n".join(md) + "\n")
    commit(t, f"Report: champion {best['family']} {best['score']} ({best['source']})", "RESULT.md", "champion")
    out = (t / "RESULT.md").read_text()
    if not beats:
        print(out)
        what = "the custom baseline" if bar is cb else f"the best simple baseline ({base_name})"
        raise NotAccepted(f"no result beats {what}; champion/ is it; see {t / 'RESULT.md'}")
    return out


def champion(t: Path, d: str) -> dict:
    """The champion's score.json, or a plain next step."""
    if not prep_written(t):
        raise Failed(f"{t}: prep.py is still the stub: run `tsf prep {d}` first")
    try:
        return json.loads((t / "champion/score.json").read_text())
    except (OSError, ValueError):
        raise Failed(f"{t}: no champion yet: run `tsf report {d}` (after `tsf train {d}`)") from None


def cmd_reproduce(a):
    t = task(a.dir)
    want = champion(t, a.dir)
    env = ensure_env()
    rec = "champion/recipe.yaml" if (t / "champion/recipe.yaml").exists() else ""  # a baseline champion has none
    sh("python", f"{KIT}/validate.py", cwd=t, env={**in_env(env), "RECIPE": rec,
                                                   **({"FORECAST": want["script"]} if want.get("script") else {}),
                                                   "AUTOHELIX_CALL": "tsf-reproduce", "AUTOHELIX_PREVIOUS": "/nonexistent"})
    got = json.loads((t / "output/valid_results.json").read_text())["valid_score"]
    same = abs(got - want["valid_score"]) <= 1e-4 * max(1.0, abs(want["valid_score"]))
    print(f"{want['metric']}: recorded {want['valid_score']}, now {got}: {'the same' if same else 'DIFFERENT'}")
    sys.exit(0 if same else 1)


def cmd_forecast(a):
    """OUT is a folder (forecast.csv and the inputs it was made from go there) or a .csv file (only the forecast).
    NEW_RAW holds the fresh raw files under the same names as raw/: prep.py reads them by name."""
    t = task(a.dir)
    script = champion(t, a.dir).get("script")
    raw, out = Path(a.raw).resolve(), Path(a.out).resolve()
    if not raw.is_dir():
        raise Failed(f"{raw} is not a folder: give the folder with the fresh raw files, named as in {t / 'raw'}")
    old = [p.relative_to(t / "raw") for p in (t / "raw").rglob("*") if p.is_file()]
    if missing := [str(p) for p in old if not (raw / p).exists()]:
        raise Failed(f"{raw} lacks {', '.join(missing)}: prep.py reads the raw files by name, so the fresh ones need "
                     f"the same names as in {t / 'raw'}")
    env = ensure_env()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) if out.suffix.lower() == ".csv" else out
        sh("python", f"{KIT}/forecast_new.py", raw, folder, cwd=t, stdout=subprocess.DEVNULL,
           env={**in_env(env), **({"FORECAST": script} if script else {})})
        if folder != out:
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(folder / "forecast.csv", out)
    print(out / "forecast.csv" if folder == out else out)


def main():
    ap = argparse.ArgumentParser(prog="tsf", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"tsf {skill.release()}")
    sub = ap.add_subparsers(dest="command")
    p = sub.add_parser("init", help="make a task folder from raw files and a request")
    p.add_argument("dir")
    p.add_argument("raw", nargs="+", help="raw files, or a folder whose contents go into raw/")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("-m", "--request", help="what to forecast, in your words")
    g.add_argument("-f", "--request-file")
    p.add_argument("--agent", default="claude-code", choices=["claude-code", "codex", "opencode"])
    p.add_argument("--model", help="agent model [claude-sonnet-5-5 for claude-code, else the CLI's default]; "
                   "settings.yaml agents.default (one role's: agents.<role>)")
    p.add_argument("--prep-model", help="model for the prep agent [claude-opus-5-5 for claude-code, else --model]")
    p.add_argument("--effort", help="agent reasoning effort [high for claude-code, else the CLI's default]")
    # Time limits only catch a hang; they must not cut a slow hypothesis (a tuned ensemble can take hours). Cost is
    # limited by -n and --cost, not by time.
    p.add_argument("--agent-timeout", default="2h", help="one agent turn, a hang guard [2h]")
    p.add_argument("--pipeline-timeout", default="12h", help="one validation of a recipe, all windows; a hang guard [12h]")
    for name, n, more, hlp in (("prep", "3", "", "agent writes prep.py, then data/"),
                               ("train", "10", " per family", "zero run and branches"),
                               ("batch", "10", " per family", "train and report every prepared task under DIR")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("dir")
        p.add_argument("-n", "--iterations", help=f"agent iterations per run [{n}; none with only --time or --cost]")
        p.add_argument("--time", help=f"wall clock per run{more}, e.g. 2h")
        p.add_argument("--cost", help=f"USD per run{more}")
        p.add_argument("--foreground", action="store_true",
                       help="stay attached to the terminal (default: run in the background, see `tsf status`)")
        if name == "prep":
            p.add_argument("--redo", action="store_true", help="the prep agent again (prep.py back to the stub)")
            p.add_argument("-m", "--request", help="with --redo: the person's answers, added to REQUEST.md")
        else:
            p.add_argument("--family", action="append", choices=FAMILIES,
                           help="only this family (repeatable); no free branches")
            p.add_argument("--no-free", action="store_true",
                           help="no free branch (free-par, beside the families)")
            p.add_argument("--no-custom", action="store_true",
                           help=f"no {CUSTOM_BRANCH} (the custom baseline is still scored and still a bar)")
            p.add_argument("--no-ensemble", action="store_true",
                           help="no ensemble branch (after the pool: improves the better of the pool and D-wabi-TSF)")
            p.add_argument("--zero-only", action="store_true",
                           help="only the zero run, no branches (e.g. before copying the task to compare agent models)")
            p.add_argument("--allow-noncommercial", action="store_true",
                           help="also models whose weights are not under a permissive licence (kept for the task)")
            p.add_argument("--allow-slow", action="store_true",
                           help="also the models marked slow in kit/zero_models.yaml: neural, RandomForest "
                                "(kept for the task)")
            p.add_argument("--exclude", action="append", metavar="MODEL",
                           help="leave out these models (names in kit/zero_models.yaml, comma-separated or repeated; "
                                "kept for the task); forecast.py refuses them in the branches too")
            p.add_argument("--cores", type=int, help="CPU cores one model may take [all] (kept for the task)")
            p.add_argument("--target-score", type=float,
                           help="a branch stops once its validation score is at or below this (kept for the task)")
            p.add_argument("--foundation-context", choices=task_settings.CONTEXTS,
                           help="how much history the pretrained models see: auto (as much as the model and the "
                                "series hold (8192 points where the model states no limit), 512 where that costs over 4x as much on this "
                                "machine), long (no cost limit, up to the model's own), short (512), choose (both, "
                                "the better validation score wins) [auto] (kept for the task)")
            p.add_argument("--parallel", action="store_true",
                           help="the family branches at once instead of one after another (each may take --cores)")
    for name in ("status", "reproduce"):
        sub.add_parser(name).add_argument("dir")
    for name, hlp in (("report", "RESULT.md and champion/, then the error analysis (`tsf errors`) in the background"),
                      ("errors", "error analysis of the champions (errors/ERRORS.md); also run by `tsf report`")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("dir")
        p.add_argument("--parallel", action="store_true",
                       help="the champions' analysts at once instead of one after another, as in tsf train")
        p.add_argument("--foreground", action="store_true",
                       help="stay attached to the terminal" + (" until the error analysis ends" if name == "report"
                                                                else " (default: in the background, see `tsf status`)"))
    p = sub.add_parser("custom-baseline", help="an existing solution as the bar to beat, and a branch that improves it")
    p.add_argument("dir")
    p.add_argument("src", help="a folder whose forecast.py follows the free branch's contract (`python forecast.py "
                               "WINDOW_DIR` reads past.csv, future.csv, task.json there and writes forecast.csv), or "
                               "an earlier task folder: its champion/ becomes the custom baseline")
    p.add_argument("--note", help="what it is, in your words (custom_baseline/SOURCE.md)")
    p.add_argument("--replace", action="store_true", help="replace the task's custom baseline (and its branch's copy)")
    p = sub.add_parser("forecast", help="the champion's forecast on fresh raw files")
    p.add_argument("dir")
    p.add_argument("raw", help="folder with the fresh raw files: same names and columns as in the task's raw/")
    p.add_argument("out", help="a folder (forecast.csv and its inputs) or a .csv file (the forecast only)")
    sub.add_parser("setup", help="build the shared environment now")
    skill.add_parser(sub)
    a = ap.parse_args()
    if a.command is None:  # bare `tsf`: the tasks here and an agent session with the skill (as bare `autohelix`)
        entry.entry(ap)
        return
    if a.command == "skill":
        skill.cmd_skill(a)
        return
    if a.command == "setup":
        from tsfactory import errors

        print(ensure_env())
        try:
            print(errors.skill_dir())
        except Failed as e:  # github.com out of reach, say: a message, not a traceback
            sys.exit(f"tsf: {e}")
        if sandbox_tools():
            print(sandbox_tools(), file=sys.stderr)
        return
    job = os.environ.pop("TSF_JOB", None) if getattr(a, "foreground", False) else None
    code = 0
    if a.command in LONG and getattr(a, "foreground", False):
        on_stops(stop_with_children)
    try:
        if a.command in LONG and sandbox_tools():  # before going to the background: seen by the caller
            print(sandbox_tools(), file=sys.stderr, flush=True)
        if a.command == "errors" and not a.foreground:  # nothing to analyse: said here, not in a background log
            from tsfactory import errors
            errors.plan(task(a.dir))
        if a.command in LONG and not a.foreground:
            start_background(a, Path(a.dir).resolve())
        else:
            globals()[f"cmd_{a.command.replace('-', '_')}"](a)
    except SystemExit as e:  # how commands end: sys.exit(code or message)
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        raise
    except Failed as e:
        code = 1
        sys.exit(f"tsf: {e}")
    except OSError as e:  # a file the step needs is missing or unreadable: say which, no traceback
        code = 1
        sys.exit(f"tsf: {e.strerror}: {e.filename}" if e.filename else f"tsf: {e}")
    except KeyboardInterrupt:
        code = 1
        sys.exit("tsf: interrupted")
    except BaseException:
        code = 1
        raise
    finally:
        if job:  # the background run records how it ended, for `tsf status`
            j = json.loads(Path(job).read_text())
            write_json(Path(job), {**j, "exit": code, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})


if __name__ == "__main__":
    main()
