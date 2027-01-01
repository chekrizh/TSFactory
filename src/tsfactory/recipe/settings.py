"""The person's choices for one task: settings.yaml in the task folder, written by `tsf train` flags.

Which zero_models.yaml entries may run (non-commercial weights, slow models, excluded ones), how many CPU cores a
model may take, and the score at which a branch stops. forecast.py refuses a ruled-out model, so a branch's agent
cannot bring it back; zero_run.py skips it. Also AutoHelix's stop command: `python kit/settings.py stop`.
The `validation` section says where the validation windows lie (kit/validation_windows.py reads it)."""
import json
import os
import sys
from pathlib import Path

import yaml

PERMISSIVE = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause",
              "ci-proto Code and Model Licence 1.0",  # Apache-2.0 plus attribution in external products (THIRD_PARTY_MODELS.md)
              "OpenMDW-1.1"}  # Linux Foundation's open model licence: use, modify, distribute without restriction
VALIDATION = {  # validation_windows.py explains each key; a task's settings.yaml may set any of them
    "checks": {"scheme": "last", "windows": 13, "step": None, "weights": "equal", "half_life": None, "exclude": [],
               "function": None},
    "agent": {"scheme": "last", "windows": "auto", "step": None, "weights": "equal", "half_life": None, "exclude": [],
              "function": None}}
DEFAULT = {"allow_noncommercial": False, "allow_slow": False, "exclude": [], "cores": None, "target_score": None,
           "parallel_windows": None, "foundation_context": "auto", "foundation_context_cost": 4,
           "foundation_context_cheap_seconds": 60, "known_bounds": False,
           "validation": VALIDATION, "agents": None, "error_analysis": {"champions": "all"}}
CONTEXTS = ("auto", "long", "short", "choose")  # foundation_context (HEADER)
HEADER = """# Your choices for training this task; `tsf train` flags write them, and you may edit them here.
# allow_noncommercial: pretrained weights not under a permissive licence (a forecast made with them may not be usable
#   commercially). allow_slow: models marked slow in kit/zero_models.yaml. exclude: model names from that file.
# cores: CPU cores one model may take (null: all). target_score: a branch stops once its validation score is at or
#   below it (null: no such stop). parallel_windows: validation windows forecast at once (null: from the
#   machine, the first window alone, then as many as half the cores and half the free memory hold at its peak; 1: one
#   after another); each gets its share of the cores (cores, or all, divided by it);
#   $TSF_PARALLEL_WINDOWS overrides it. 4 made a 13-window check about 2.5x faster, same scores (a torch model on the
#   CPU moves slightly with fewer cores; a recipe that tunes with a time limit may try fewer candidates).
# foundation_context: how much history the pretrained (foundation) models see. auto: as much as the model takes and
#   the longest series has (8192 points where the model states no limit), stepping down 8192 -> 4096 -> 2048 -> 512 when
#   the model fails or when one window with that context takes both more than foundation_context_cost times as long
#   as with 512 on this machine and more than foundation_context_cheap_seconds longer. long: the same without that cost limit and up to the model's own limit.
#   short: 512 (TSFactory 0.10 and earlier). choose: both 512 and the long context on every validation window, the
#   better score wins: sound only when the validation windows score as the forecast will be judged.
# known_bounds: for forecast known columns (weather, a plan), the zero run also scores its best model with the other
#   bound of their future (actual if the task's source is naive, else naive) and reports both: one more validation run.
#   false (default): not run; the choice never depends on it.
# validation: where the validation windows lie (kit/validation_windows.py explains each key). checks: the windows of
#   the checks after each iteration, the zero run, the champion and the pool (default the last 13, one horizon apart);
#   agent: the windows the agent scores its own tries on (default AutoGluon's 5/3/2, the last of the same ones).
#   windows: auto = AutoGluon's 5/3/2 by series count, as TSFactory 0.3 and earlier used for both.
# agents: the model and reasoning effort of every agent tsf starts. default: all of them; then one entry per role
#   that differs (prep, statistical, trees, foundation, neural, free-par, custom-baseline-branch, ensemble, and the error
#   analysis's error-analyst, one per champion, and error-summary), e.g.
#   free-par: {model: claude-opus-5-5}. A key a role leaves out comes from default; one default leaves out is the agent
#   CLI's own. `tsf init --model/--prep-model/--effort` write it; each run writes it into autohelix/<role>/config.yaml.
# error_analysis: the champions `tsf errors` (and `tsf report` after it) analyses. {champions: all}: each family's
#   result, the free branches', the ensemble branch's and the final champion; or a list of their names, e.g.
#   {champions: [ensemble, trees]}; false: no error analysis.
"""


def load(task: Path = Path(".")) -> dict:
    s = dict(DEFAULT)
    for f in ("licenses.yaml", "settings.yaml"):  # licenses.yaml: tasks made before settings.yaml
        if (task / f).exists():
            s.update(yaml.safe_load((task / f).read_text()) or {})
    return s


def save(task: Path, s: dict) -> None:
    (task / "settings.yaml").write_text(HEADER + yaml.safe_dump(s, sort_keys=False))


def why_not(name: str, entry: dict, s: dict):
    """Why the settings rule out this zero_models.yaml entry (with the flag that allows it), or None."""
    lic = entry.get("license")
    if name in (s.get("exclude") or []):
        return "excluded (settings.yaml exclude)"
    if lic and lic not in PERMISSIVE and not s.get("allow_noncommercial"):
        return f"weights under {lic} (tsf train --allow-noncommercial runs it)"
    if entry.get("slow") and not s.get("allow_slow"):
        return "slow (tsf train --allow-slow runs it)"
    return None


def matches(entry: dict, spec: dict) -> bool:
    """A recipe's model is the entry's model: same class, and same inner model where the class wraps several
    (StatsForecastModel AutoARIMA vs AutoETS, RNNModel LSTM)."""
    m = entry["model"]
    inner = (m.get("params") or {}).get("model")
    return m["class"] == spec["class"] and (inner is None or inner == (spec.get("params") or {}).get("model"))


def refusal(spec: dict, zero_models: dict, s: dict):
    """The message for a recipe model the settings rule out, or None."""
    for fam in zero_models.values():
        for name, e in fam.items():
            if matches(e, spec) and (why := why_not(name, e, s)):
                return f"{spec['class']} ({name}): {why}"
    return None


def stop() -> int:
    """AutoHelix stop command: 0 (stop) once the accepted validation score reaches target_score, else 1."""
    try:
        target = load()["target_score"]
        if target is None:
            return 1
        score = json.loads(Path(os.environ["AUTOHELIX_METRICS"]).read_text())["valid_score"]
        if score <= float(target):
            print(f"valid_score {score} <= target_score {target}")
            return 0
        return 1
    except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError) as e:  # exit 1 would read as "keep going"
        print(f"stop check failed: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__" and sys.argv[1:] == ["stop"]:
    sys.exit(stop())
