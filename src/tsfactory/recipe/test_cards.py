"""Trick cards (kit/tricks/<name>.md): every step option has one, the MENU table and the cards match, and each
card's Default snippet is valid YAML."""
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))


def test_every_option_has_a_card_and_the_menu_points_to_cards():
    from stages import covariates, post, target
    cards = {p.stem for p in (HERE / "tricks").glob("*.md")}
    options = set(target.STEPS) - {"darts"} | set(covariates.ON_DATA) | set(covariates.ON_TARGET) | set(post.STEPS)
    assert options <= cards, options - cards
    menu = (HERE / "MENU.md").read_text()
    linked = set(re.findall(r"^\|[^|]+\|[^|]+\| (\w+) \|$", menu, re.M)) - {"Card"}
    assert linked == cards, (linked ^ cards)


def test_card_defaults_parse():
    for p in (HERE / "tricks").glob("*.md"):
        text = p.read_text()
        assert "**Default:**" in text, f"{p.name}: no **Default:**"
        m = re.search(r"\*\*Default:\*\* `([^`]+)`", text)  # a recipe fragment, or prose (e.g. "off")
        if m and ":" in m.group(1):
            assert isinstance(yaml.safe_load(m.group(1).replace("<", "").replace(">", "")), (dict, list)), p.name
