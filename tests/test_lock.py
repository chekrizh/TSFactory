"""The shared environment's lock against the machine (issue #1). The Mac lock is arm64 only: on an x86_64 Python on a
Mac (Rosetta on Apple Silicon, or an Intel Mac) `tsf setup` stops with what to do, before uv fails to resolve."""
import pytest

from tsfactory import cli


def machine(monkeypatch, tmp_path, plat, mach, translated, own_lock=False):
    """This process seen as plat/mach (under Rosetta or not); the environment is built nowhere: build_env records."""
    monkeypatch.setenv("TSF_HOME", str(tmp_path / "home"))
    if own_lock:
        (tmp_path / "my.lock").write_text("# mine\n")
        monkeypatch.setenv("TSF_LOCK", str(tmp_path / "my.lock"))
    else:
        monkeypatch.delenv("TSF_LOCK", raising=False)
    monkeypatch.setattr(cli.sys, "platform", plat)
    monkeypatch.setattr(cli.platform, "machine", lambda: mach)
    monkeypatch.setattr(cli, "rosetta", lambda: translated)
    built = []
    monkeypatch.setattr(cli, "build_env", lambda env: built.append(cli.lock().name))
    return built


@pytest.mark.parametrize("plat, mach, translated, lock", [
    ("darwin", "arm64", False, "requirements.lock"),
    ("linux", "x86_64", False, "requirements-linux.lock"),
    ("linux", "aarch64", False, "requirements-linux.lock"),  # as before: Linux is not checked here
])
def test_a_lock_that_fits_builds(monkeypatch, tmp_path, plat, mach, translated, lock):
    built = machine(monkeypatch, tmp_path, plat, mach, translated)
    cli.ensure_env()
    assert built == [lock]


@pytest.mark.parametrize("translated, says", [(True, "Rosetta"), (False, "Intel Mac")])
def test_x86_64_mac_stops_before_building(monkeypatch, tmp_path, translated, says):
    built = machine(monkeypatch, tmp_path, "darwin", "x86_64", translated)
    with pytest.raises(cli.Failed, match=says) as e:
        cli.ensure_env()
    assert "TSF_LOCK" in str(e.value) and built == []


@pytest.mark.parametrize("plat, mach, translated", [("darwin", "x86_64", True), ("darwin", "x86_64", False),
                                                    ("darwin", "arm64", False), ("linux", "x86_64", False)])
def test_own_lock_builds_anywhere(monkeypatch, tmp_path, plat, mach, translated):
    built = machine(monkeypatch, tmp_path, plat, mach, translated, own_lock=True)
    cli.ensure_env()
    assert built == ["my.lock"]


def test_a_ready_environment_is_used_as_it_is(monkeypatch, tmp_path):
    """An environment already built (e.g. with TSF_LOCK earlier) is not checked again."""
    built = machine(monkeypatch, tmp_path, "darwin", "x86_64", True)
    env = cli.env_dir()
    env.mkdir(parents=True)
    (env / ".ready").write_text("x\n")
    assert cli.ensure_env() == env and built == []
