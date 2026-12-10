"""AutoHelix gate: try the recipe's stages in order. Usage (a gate, from the candidate copy):
python kit/stage_gate.py recipes/<family>.yaml

While a stage is untried (STAGES order), a candidate must change that stage's recipe key, or it is rejected with the
stage's name. A stage counts as tried once any earlier iteration of this run changed it, accepted or rejected by the
metric gate on its score (an attempt this gate rejected, one that failed without a forecast, or one that changed
no forecast does not count). Once every stage was tried, every candidate passes.
The metric gate still judges each step: tried is not accepted. Reads $AUTOHELIX_RUN_DIR/history.jsonl (each
iteration's base commit and candidate tree) and git; outside AutoHelix it passes."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

STAGES = [("target", "target"), ("covariates", "covariates"), ("combine", "ensemble"), ("post", "post"),
          ("tune", "tune")]  # (stage, its recipe key), in the order STRATEGY.md gives


def recipe(ref, path, git_dir):
    r = subprocess.run(["git", "-C", git_dir, "show", f"{ref}:{path}"], capture_output=True, text=True, check=False)
    return (yaml.safe_load(r.stdout) or {}) if r.returncode == 0 else {}


def touched(old, new):
    """The stages whose recipe key differs between two recipes."""
    return {s for s, k in STAGES if old.get(k) != new.get(k)}


def tried(run_dir, path, project):
    done = set()
    for x in (run_dir / "history.jsonl").read_text().splitlines():
        h = json.loads(x) if x.strip() else {}
        # a try = a step that produced a new forecast and was scored: accepted, or rejected on its measured score.
        # Not a try: rejected by this gate, a failed step (no forecast: a failed test or pipeline, no score), or one
        # whose forecast equals the last accepted (forecast_changed)
        scored = h.get("accepted") or re.match(r"metric gate: valid_score [-+0-9.eE]+ (is |does not improve|improves on)", h.get("reason") or "")
        if not h.get("iteration") or not h.get("tree") or not h.get("base") or not scored:
            continue
        done |= touched(recipe(h["base"], path, project), recipe(h["tree"], path, project))
    return done


def main():
    path = sys.argv[1]
    run_dir, base = os.environ.get("AUTOHELIX_RUN_DIR"), os.environ.get("AUTOHELIX_BASE")
    project = os.environ.get("AUTOHELIX_PROJECT", ".")
    if not run_dir and Path(".autohelix-iteration/history.jsonl").exists():
        # the agent's own copy: AutoHelix hides the run dir there, but seeds its history and builds the copy on the
        # base commit (HEAD, objects borrowed from the project), so the agent gets the answer the real gate will give
        run_dir, base, project = ".autohelix-iteration", "HEAD", "."
    if not run_dir or not base or os.environ.get("AUTOHELIX_ITERATION", "0") == "0":
        return 0  # the baseline, or not under AutoHelix
    done = tried(Path(run_dir), path, project)
    todo = [s for s, _ in STAGES if s not in done]
    if not todo:
        print("stage gate: every stage was tried; any change passes")
        return 0
    now = touched(recipe(base, path, "."), yaml.safe_load(Path(path).read_text()) or {})
    key = dict(STAGES)[todo[0]]
    if todo[0] in now:
        print(f"stage gate: this step tries the stage {todo[0]} ({key}); not tried yet after it: {', '.join(todo[1:]) or 'none'}")
        return 0
    print(f"stage gate (kit/stage_gate.py): the next untried stage is {todo[0]}: change the recipe key `{key}` in this "
          f"step (kit/MENU.md, kit/STRATEGY.md). Stages not tried yet: {', '.join(todo)}. This step changed: "
          f"{', '.join(sorted(now)) or 'no stage'}. A try the metric gate rejects on its score still counts as tried; a failed one (no forecast) does not.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
