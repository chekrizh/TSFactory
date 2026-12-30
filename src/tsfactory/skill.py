"""`tsf skill install|export`: copy the packaged skill where an agent discovers it.

Modeled on autohelix/skill.py (AutoHelix 0.2.0): the same discovery folders per agent, the same version stamp
after the front matter (so a copy that outlives an upgrade can say it is stale), the same safe write (check every
path first, replace files atomically, keep unrelated files)."""
import os
import stat
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

SKILL_NAME = "tsfactory"
SKILL_DIR = Path(__file__).resolve().parent / "skills" / SKILL_NAME
PROJECT_LOCATIONS = {"claude-code": Path(".claude/skills"), "codex": Path(".agents/skills"),
                     "opencode": Path(".opencode/skills")}
USER_LOCATIONS = {"claude-code": Path(".claude/skills"), "codex": Path(".agents/skills"),
                  "opencode": Path(".config/opencode/skills")}
STAMP = ("> Written for TSFactory {version}. Run `tsf --version` first: if it prints another version, tell the "
         "user this copy of the skill may be out of date and suggest reinstalling it (`tsf skill install --force` "
         "with the same `--agent` and `--scope`).\n")


RELEASE = "Known columns: what arrives on the horizon"  # this version's short name (CHANGELOG.md heading); changes with every release


def release() -> str:
    """The version and its short name, as `tsf --version` and the start screen show them."""
    return f"{version()} ({RELEASE})"


def version() -> str:
    try:
        return package_version("tsfactory")
    except PackageNotFoundError:
        return "dev"


def stamped(skill_md: bytes, ver: str) -> bytes:
    text = skill_md.decode("utf-8")
    end = text.index("\n---\n", 3) + len("\n---\n")  # the front matter opens the file
    return (text[:end] + "\n" + STAMP.format(version=ver) + text[end:]).encode("utf-8")


def bundled() -> dict:
    files = {p.relative_to(SKILL_DIR): p.read_bytes() for p in sorted(SKILL_DIR.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts}
    files[Path("SKILL.md")] = stamped(files[Path("SKILL.md")], version())
    return files


def export_skill(dest: Path, force: bool = False) -> None:
    if dest.is_symlink():
        sys.exit(f"Skill destination is a symlink: {dest}")
    if dest.exists() and not force:
        sys.exit(f"Skill destination already exists: {dest}\nUse --force to overwrite bundled files.")
    if dest.exists() and not dest.is_dir():
        sys.exit(f"Skill destination is not a directory: {dest}")
    files = bundled()
    for rel in files:  # check everything before writing anything
        target = dest / rel
        for parent in [target, *target.parents]:
            if parent == dest:
                break
            if parent.is_symlink():
                sys.exit(f"Bundled skill path is a symlink: {parent}")
            if parent.exists() and (not parent.is_file() if parent == target else not parent.is_dir()):
                sys.exit(f"Bundled skill path has an incompatible type: {parent}")
    try:
        for rel, content in files.items():
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            # replace, don't truncate: a hard link to a bundled file must not change an unrelated file
            mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else 0o644
            fd, tmp = tempfile.mkstemp(dir=target.parent)
            try:
                with os.fdopen(fd, "wb") as out:
                    out.write(content)
                os.chmod(tmp, mode)
                os.replace(tmp, target)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
    except OSError as e:
        sys.exit(f"Could not write skill to {dest}: {e}")


def installed(project: Path) -> bool:
    """The skill is where some agent discovers it: in the user's folders or this project's."""
    places = [Path.home() / d for d in USER_LOCATIONS.values()] + [project / d for d in PROJECT_LOCATIONS.values()]
    return any((d / SKILL_NAME / "SKILL.md").exists() for d in places)


def add_parser(sub) -> None:
    p = sub.add_parser("skill", help="install the skill for your agent (claude-code, codex, opencode)")
    ss = p.add_subparsers(dest="skill_command", required=True)
    i = ss.add_parser("install", help="into the agent's discovery folder")
    i.add_argument("--agent", required=True, choices=list(PROJECT_LOCATIONS))
    i.add_argument("--scope", default="project", choices=["project", "user"], help="[project]")
    i.add_argument("--path", "-p", help="project folder [current]; only with --scope project")
    i.add_argument("--force", action="store_true", help="overwrite the bundled files of an installed copy")
    e = ss.add_parser("export", help="into any folder")
    e.add_argument("destination")
    e.add_argument("--force", action="store_true")


def cmd_skill(a) -> None:
    if a.skill_command == "export":
        dest = Path(a.destination).absolute()
        export_skill(dest, a.force)
        print(f"Exported the TSFactory skill to {dest}")
        return
    if a.scope == "user":
        if a.path:
            sys.exit("--path is only for --scope project")
        dest = Path.home() / USER_LOCATIONS[a.agent] / SKILL_NAME
    else:
        project = Path(a.path or ".").resolve()
        if not project.is_dir():
            sys.exit(f"Not a folder: {project}")
        dest = project / PROJECT_LOCATIONS[a.agent] / SKILL_NAME
    export_skill(dest, a.force)
    print(f"Installed the TSFactory skill at {dest}")
    print('Ask your agent: "use TSFactory to forecast ..." in any repository with data.')
