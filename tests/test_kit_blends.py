"""The kit's dev tests of the blends whose forecasts the error analysis reads (kit/pool.py, kit/dwabi_tsf.py), run
with the rest of tests/: in the kit's own environment (`tsf setup` builds it; its models are not in this one)."""
import subprocess

import pytest

from tsfactory import cli


def test_the_blend_scripts_kit_tests_pass():
    env = cli.env_dir()
    if not (env / ".ready").exists():
        pytest.skip(f"the kit's environment is not built ({env}): run `tsf setup` to run these")
    r = subprocess.run([str(env / "bin/python"), "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_pool.py",
                        "test_dwabi_tsf.py"], cwd=cli.RECIPE, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
