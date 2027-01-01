"""A closed terminal stops a `--foreground` long run as `kill` does (unless it runs under nohup), and the commands that
commit to a task (prep, custom-baseline) refuse while `tsf train` runs on it, as a second train does."""
import argparse
import fcntl
import signal

import pytest

from tsfactory import cli


def hold(t):
    (t / ".tsf").mkdir(exist_ok=True)
    lk = open(t / ".tsf/train.lock", "w")  # noqa: SIM115 -- held for the test, closed by it
    fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lk


@pytest.mark.parametrize("command", ["prep", "custom-baseline"])
def test_a_committing_command_refuses_while_train_runs(tmp_path, monkeypatch, command):
    monkeypatch.setattr(cli, "ensure_env", lambda: tmp_path)
    monkeypatch.setattr(cli.entry, "is_task", lambda t: True)
    lk = hold(tmp_path)
    a = argparse.Namespace(dir=str(tmp_path), request=None, redo=False, src=str(tmp_path), replace=False, note=None)
    with pytest.raises(cli.Failed, match="already running"):
        cli.cmd_prep(a) if command == "prep" else cli.cmd_custom_baseline(a)
    lk.close()


def test_the_stops_of_a_foreground_run(monkeypatch):
    got = {}
    monkeypatch.setattr(cli.signal, "signal", lambda s, h: got.__setitem__(s, h))
    monkeypatch.setattr(cli.signal, "getsignal", lambda s: signal.SIG_DFL)
    cli.on_stops()
    assert got == {signal.SIGTERM: cli.stop_with_children, signal.SIGHUP: cli.stop_with_children}
    got.clear()
    monkeypatch.setattr(cli.signal, "getsignal", lambda s: signal.SIG_IGN)  # nohup: the hang-up stays ignored
    cli.on_stops()
    assert got == {signal.SIGTERM: cli.stop_with_children}


def test_a_hang_up_stops_the_children_with_sigterm_even_with_no_terminal(monkeypatch):
    sent, ended = [], []
    monkeypatch.setattr(cli, "descendants", lambda pid: [111])
    monkeypatch.setattr(cli, "alive", lambda p: not sent)
    monkeypatch.setattr(cli.os, "kill", lambda p, s: sent.append((p, s)))
    monkeypatch.setattr(cli.os, "_exit", ended.append)

    def gone(*a, **k):
        raise OSError(5, "Input/output error")  # print to a terminal that is gone

    monkeypatch.setattr("builtins.print", gone)
    cli.stop_with_children(signal.SIGHUP, None)
    assert sent == [(111, signal.SIGTERM)] and ended == [128 + signal.SIGHUP]
