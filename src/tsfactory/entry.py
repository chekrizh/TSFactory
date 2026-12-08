"""Bare `tsf` in a terminal: the task folders here, then an offer to start a coding agent with the skill.

Modeled on the entry screen of AutoHelix 0.2.0 (`autohelix/cli.py`: `_entry`, `_agent_argv`, `first_prompt`).
Nothing is installed or written: the first prompt names the bundled SKILL.md, and Claude Code gets `--add-dir`
so it may read the skill. Not a terminal (a script, an agent's shell): the help, exit 2."""
import json
import os
import shlex
import shutil
import sys
from pathlib import Path

from tsfactory.skill import SKILL_DIR, version

AGENTS = {"claude-code": "Claude Code", "codex": "Codex", "opencode": "OpenCode"}
EXECUTABLES = {"claude-code": "claude", "codex": "codex", "opencode": "opencode"}
README = Path(__file__).resolve().parent / "README.md"  # force-included into the wheel; absent in a checkout
STUB = "is not written yet"  # in the prep.py stub (cli.STUB)
NEXT = {"new": "tsf prep {d}", "prepared": "tsf train {d} ...", "trained": "tsf report {d}",
        "reported": "tsf reproduce {d}"}


def executable(agent: str) -> str:
    """What starts the agent: $AUTOHELIX_<CLI>_CMD (as AutoHelix finds it), else its name."""
    return os.environ.get(f"AUTOHELIX_{agent.upper().replace('-', '_')}_CMD") or EXECUTABLES[agent]


def is_task(d: Path) -> bool:
    return (d / "kit/zero_models.yaml").is_file() and (d / "autohelix").is_dir()


def state(t: Path) -> tuple:
    """(state, one line) from what is on disk; see skills/tsfactory/references/task-folder.md."""
    for cmd, st in (("train", "training"), ("prep", "preparing")):  # a background run not finished (tsf status: more)
        try:
            j = json.loads((t / ".tsf" / f"{cmd}.json").read_text())
        except (OSError, ValueError):
            continue
        if "exit" not in j:
            return st, f"since {j.get('started', '?')}: `tsf status` says whether it still runs"
    if (t / "champion/score.json").is_file():
        try:
            s = json.loads((t / "champion/score.json").read_text())
            return "reported", f"{s.get('metric', '')} {s.get('valid_score', '')}, {s.get('family', '')}".strip()
        except (OSError, ValueError):
            return "reported", ""
    if any((t / "zero").glob("*/results.json")):  # the zero run is the first thing `tsf train` writes
        return "trained", ""
    if (t / "data/task.json").is_file():
        try:
            p = json.loads((t / "data/task.json").read_text())
            return "prepared", f"{','.join(p.get('target_columns', []))}, {p.get('freq')}, horizon {p.get('horizon')}, {p.get('metric')}"
        except (OSError, ValueError):
            return "prepared", ""
    prep = t / "prep.py"
    return ("new", "") if not prep.is_file() or STUB in prep.read_text() else ("prepared", "data/ not built")


def find_tasks(root: Path) -> list:
    """Task folders at root and up to two levels below (forecast/<name>/), skipping hidden folders."""
    found = []
    for d in [root, *root.glob("*/"), *root.glob("*/*/")]:
        if not any(part.startswith(".") for part in d.relative_to(root).parts) and is_task(d):
            found.append(d)
    return sorted(set(found))


def first_prompt(agent: str, project: Path, tasks: list) -> str:
    """Facts only; how the session opens and goes on is the skill's."""
    tsf = shutil.which("tsf")
    parts = [f"Read `{SKILL_DIR / 'SKILL.md'}` and follow it: you are helping me with TSFactory in this project "
             f"({project})."]
    tools = [f"`tsf` below means `{shlex.quote(tsf)}`." if tsf else "",
             f"TSFactory's README is `{README}`." if README.is_file() else ""]
    if any(tools):
        parts.append(" ".join(t for t in tools if t))
    if tasks:
        lines = []
        for t in tasks:
            st, line = state(t)
            rel = os.path.relpath(t, project)
            lines.append(f"- {rel}: {st}" + (f" ({line})" if line else "") + f"; next: `{NEXT[st].format(d=rel)}`")
        parts.append("Task folders:\n" + "\n".join(lines))
    else:
        parts.append("There are no task folders here yet.")
    parts.append(f"This session runs in {AGENTS[agent]} (`tsf init --agent {agent}`). I started it from TSFactory's "
                 "start screen" + (", which showed me these tasks" if tasks else "") + "; open as the skill says.")
    return "\n\n".join(parts)


def agent_argv(agent: str, project: Path, prompt: str) -> list:
    cmd = executable(agent)
    if agent == "claude-code":  # --add-dir lets it read the skill and the README outside the project
        dirs = [str(SKILL_DIR)] + ([str(README.parent)] if README.is_file() else [])
        return [cmd, "--add-dir", *dirs, "--", prompt]
    if agent == "codex":  # reads outside the workspace without a flag
        return [cmd, prompt]
    return [cmd, str(project), "--prompt", prompt]


def ask(question: str, options: list) -> int:
    """Index of the chosen option; Enter = the first; q quits. Plain prompts, no terminal tricks."""
    if len(options) == 1:
        answer = input(f"  {question} [Enter / q] ").strip().lower()
        if answer == "q":
            raise SystemExit(0)
        return 0
    print(f"  {question}")
    for i, o in enumerate(options, 1):
        print(f"    {i}. {o}")
    while True:
        answer = input("  Choose [1 / q] ").strip().lower() or "1"
        if answer == "q":
            raise SystemExit(0)
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return int(answer) - 1


def entry(parser) -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.print_help(sys.stderr)
        print("\nRun `tsf` in a terminal to start an agent with TSFactory.", file=sys.stderr)
        raise SystemExit(2)
    project = Path.cwd().resolve()
    tasks = find_tasks(project)
    print(f"\n  TSFactory {version()} · {project}\n")
    for t in tasks:
        st, line = state(t)
        print(f"  {os.path.relpath(t, project):<30} {st:<9} {line}".rstrip())
    if not tasks:
        print("  No task folders here yet.")
    found = [a for a in AGENTS if shutil.which(executable(a))]
    if not found:
        print("\n  No coding agent found: install Claude Code (`claude`), Codex (`codex`) or OpenCode (`opencode`).\n"
              "  `tsf --help` lists the commands to run by hand.")
        raise SystemExit(1)
    print()
    try:
        agent = found[ask("Start an agent with TSFactory:" if len(found) > 1 else
                          f"Start {AGENTS[found[0]]} with TSFactory?", [AGENTS[a] for a in found])]
    except (EOFError, KeyboardInterrupt):
        raise SystemExit(130)
    argv = agent_argv(agent, project, first_prompt(agent, project, tasks))
    print(f"\n  Starting {AGENTS[agent]} with the TSFactory skill…", flush=True)
    try:
        os.execvp(argv[0], argv)  # the agent's session replaces this process
    except OSError as e:
        raise SystemExit(f"Could not start {argv[0]}: {e}")
