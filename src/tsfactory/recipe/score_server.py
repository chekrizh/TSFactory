"""The agent's scoring tool `score` (MCP server `tsf`; Claude Code shows it as mcp__tsf__score).

Why: the agent's own shell runs in Claude Code's sandbox, where joblib gets no worker processes and torch no GPU, so
its tries on the inner windows were several times slower than the checks. Claude Code starts this server outside the
sandbox (a stdio MCP server, `tsf init` names it in the configs' --mcp-config), so a try here runs as the checks do.
It runs `kit/validate.py --inner` (with `--windows 1`: the last inner window only) in the agent's working copy (the server's cwd): never the
validation windows (no AUTOHELIX_CALL in its environment). One try at a time per copy: a second call while one runs
gets "busy" at once, not a queue. Each try stops at its deadline (whole process group killed), also when the call is
cancelled or Claude Code exits. Its full output goes to output/score/<time>.log (output/ is not committed).
The agent's code (recipe members' scripts, a free branch's forecast.py) runs here outside the sandbox, as it does in
the checks after the iteration (accepted: basic hygiene, not a security boundary).
Plain JSON-RPC over stdin/stdout (MCP stdio transport), no dependencies. `--turn`: the agent's turn limit (2h, 90m, 600s).
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--turn", default="2h", help="the agent's turn limit: a try ends 2 minutes before it")
_turn = ap.parse_args().turn
TURN = float(_turn[:-1]) * {"s": 1, "m": 60, "h": 3600}[_turn[-1]] if _turn[-1] in "smh" else float(_turn)
START = time.time()  # Claude Code starts the server with the agent's turn
TASK = Path.cwd()
KEEP_ENV = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER", "LOGNAME", "SHELL", "VIRTUAL_ENV", "HF_HOME",
            "HF_HUB_OFFLINE", "HF_HUB_CACHE", "TORCH_HOME", "XDG_CACHE_HOME", "TSF_HOME", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "PYTORCH_ENABLE_MPS_FALLBACK", "CUDA_VISIBLE_DEVICES")
MIN_TRY = 60  # seconds: less is no try
TAIL = 60  # lines of output returned; the log has all of it
DESCRIPTION = """Scores a forecasting recipe on the inner windows: as many windows as the validation windows, right \
before them, run exactly as the checks after the iteration run the validation windows (with worker processes and the \
GPU, which your sandboxed shell lacks). Use it to compare variants within an iteration; it never scores the validation \
windows, and `python kit/validate.py` in your shell is refused. Give exactly one of `recipe` (a YAML file under \
recipes/, e.g. "recipes/trees.yaml") or `folder` (a free branch's folder holding forecast.py, e.g. "free_par"). \
`windows: 1` scores only the last inner window, for a time estimate (forecast.py time per window). One try at a \
time: while one runs, another call returns "busy" with how long it has run; wait for it to end instead of calling in a \
loop. A try takes seconds to tens of minutes and stops at `deadline_s` (default and maximum: your turn's time left \
minus 2 minutes). Returns: ok/failed/timed_out, seconds, whether the recipe changed during the try, the output's last \
lines (per window: score and seasonal naive; then the score, spread, forecast.py time, simple baselines, noise check, \
error analysis, ANOMALY lines) and the path of the full log."""
SCHEMA = {"type": "object", "additionalProperties": False, "properties": {
    "recipe": {"type": "string", "description": "YAML recipe under recipes/, e.g. recipes/trees.yaml"},
    "folder": {"type": "string", "description": "free branch only: the folder holding forecast.py, e.g. free_par"},
    "windows": {"type": "integer", "enum": [1], "description": "1: the last inner window only, for timing"},
    "deadline_s": {"type": "integer", "minimum": 60, "description": "stop the try after this many seconds"}}}

out_lock, running = threading.Lock(), {}  # request id -> the try's process


def send(msg):
    with out_lock:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


def digest(p: Path) -> str:
    files = sorted(f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts) if p.is_dir() else [p]
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(p.parent)).encode() + f.read_bytes())
    return h.hexdigest()[:12]


def refuse(text):
    return text, True


def target(args: dict):
    """(env, path, label) for a valid call, else the refusal text."""
    recipe, folder = args.get("recipe"), args.get("folder")
    unknown = sorted(set(args) - set(SCHEMA["properties"]))
    problem = (f"validation: unknown argument(s) {unknown}; give recipe or folder, and optionally windows=1, deadline_s"
               if unknown else
               "validation: give exactly one of recipe (e.g. recipes/trees.yaml) or folder (e.g. free_par)"
               if bool(recipe) == bool(folder) else
               f"precondition: {TASK} is not a prepared TSFactory task (kit/validate.py, data/task.json)"
               if not (TASK / "kit/validate.py").is_file() or not (TASK / "data/task.json").is_file() else None)
    if problem:
        return problem
    env = {k: v for k, v in os.environ.items() if k in KEEP_ENV}  # no AUTOHELIX_CALL: never the validation windows
    p = (TASK / (recipe or folder)).resolve()
    if recipe:
        if not p.is_relative_to((TASK / "recipes").resolve()) or p.suffix not in (".yaml", ".yml") or not p.is_file():
            return f"validation: recipe {recipe!r} is not a YAML file under recipes/ (e.g. recipes/trees.yaml)"
        env["RECIPE"] = str(p.relative_to(TASK))
    elif (not p.is_relative_to(TASK) or p == TASK or p.parts[len(TASK.parts)] in ("kit", "data", "recipes", "output")
            or not (p / "forecast.py").is_file()):
        return f"validation: folder {folder!r} is not a folder of the task holding forecast.py (e.g. free_par)"
    else:
        env["FORECAST"] = str((p / "forecast.py").relative_to(TASK))
    return env, p, recipe or folder


def score(rid, args: dict):
    """(text, is_error)."""
    t = target(args)
    if isinstance(t, str):
        return refuse(t)
    env, p, label = t
    left = TURN - (time.time() - START) - 120
    deadline = min(args.get("deadline_s") or left, left)
    if deadline < MIN_TRY:
        return refuse(f"precondition: {left:.0f}s left in your turn, too little for a try; end the iteration")
    log_dir = TASK / "output/score"
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / ".lock", "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.seek(0)
            return (f"busy: a try is running ({lock.read().strip()}). Wait for it to end; do not call again in a loop.",
                    False)
        lock.seek(0), lock.truncate()
        lock.write(f"{label}, started {time.strftime('%H:%M:%S')}, stops at the latest at "
                   f"{time.strftime('%H:%M:%S', time.localtime(time.time() + deadline))}")
        lock.flush()
        cmd = [sys.executable, "kit/validate.py"] + ["--inner"] + (["--windows", "1"] if args.get("windows") == 1 else [])
        return run(rid, cmd, env, p, deadline)


def run(rid, cmd, env, p, deadline):
    label, h0 = str(p.relative_to(TASK)), digest(p)
    log = TASK / "output/score" / f"{time.strftime('%Y%m%d-%H%M%S')}-{h0}.log"
    t0 = time.time()
    with open(log, "w") as f:
        proc = subprocess.Popen(cmd, cwd=TASK, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        running[rid] = proc
        try:
            proc.wait(timeout=deadline)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            kill(proc)
            running.pop(rid, None)
    secs = time.time() - t0
    tail = "\n".join(log.read_text(errors="replace").splitlines()[-TAIL:])[-6000:]
    changed = digest(p) != h0
    state = "timed_out" if timed_out else ("ok" if proc.returncode == 0 else "failed")
    head = {"ok": f"ok: scored {label} in {secs:.0f}s",
            "failed": f"failed: validate.py exited {proc.returncode} after {secs:.0f}s (the error is in the lines below)",
            "timed_out": f"timed_out: stopped at the deadline after {secs:.0f}s (try windows=1 for the time per "
                         "window, or a lighter variant)"}[state]
    stale = (f"\nNOTE: {label} changed during the try: this score is of its content at the start (not the current "
             "one); score it again.") if changed else ""
    return f"{head}{stale}\nfull log: {log.relative_to(TASK)}\n---\n{tail}", state != "ok" or changed


def kill(proc):
    """The whole process group: validate.py, forecast.py and their workers."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def call(rid, params):
    try:
        text, err = (score(rid, params.get("arguments") or {}) if params.get("name") == "score"
                     else refuse(f"unknown tool {params.get('name')!r}; the tool is `score`"))
    except Exception as e:  # noqa: BLE001 - one answer per call, whatever happens
        text, err = f"error: {type(e).__name__}: {e}", True
    send({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": text}], "isError": err}})


def main():
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        method, rid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": rid, "result": {
                "protocolVersion": params.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}},
                "serverInfo": {"name": "tsf", "version": "1"}}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": rid, "result": {"tools": [{
                "name": "score", "description": DESCRIPTION, "inputSchema": SCHEMA,
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True,
                                "openWorldHint": False}}]}})
        elif method == "tools/call":
            threading.Thread(target=call, args=(rid, params), daemon=True).start()
        elif method == "notifications/cancelled":
            proc = running.get(params.get("requestId"))
            proc and kill(proc)
        elif method == "ping":
            send({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif rid is not None:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}})
    for proc in list(running.values()):  # Claude Code went away: no try outlives it
        kill(proc)


if __name__ == "__main__":
    main()
