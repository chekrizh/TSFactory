"""The recipe's stages (docs: MENU.md). Each stage module holds a registry {name: function}; a recipe lists steps as
[{name: spec}, ...] and runs them in order."""
import sys


def steps(lst, known, where):
    """[{name: spec}, ...] -> [(name, spec)]; an unknown name stops with the known ones."""
    out = []
    for x in lst or []:
        if not (isinstance(x, dict) and len(x) == 1):
            sys.exit(f"recipe {where}: each step is one {{name: spec}}, got {x!r}")
        (name, spec), = x.items()
        if name not in known:
            sys.exit(f"recipe {where}: unknown step {name!r}; known: {', '.join(sorted(known))}")
        out.append((name, spec))
    return out
