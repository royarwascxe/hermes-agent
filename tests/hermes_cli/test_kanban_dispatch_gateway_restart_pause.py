"""``hermes kanban dispatch`` and the standalone daemon hold spawning while a gateway restart is pending.

The gateway publishes its restart pause in ``gateway_state.json``. A dispatch pass outside the
gateway that ignored it spawned workers whose turns the waiting gateway then had to run, so the
restart never found an idle moment. Only a live writer counts: a dead pid or a pid whose process
start time differs from the record is a stale file and is ignored.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from gateway.status import get_process_start_time
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_ops


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    import hermes_cli.profiles as profmod
    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    import hermes_cli.config as cfgmod
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {"kanban": {}})
    monkeypatch.setattr(cfgmod, "load_config_readonly", lambda *a, **k: {"kanban": {}})
    return home


def _write_state(home: Path, *, pid: int, start_time, since: float = 1_765_000_000.0) -> None:
    record = {"pid": pid, "start_time": start_time, "kind": "hermes-gateway", "gateway_state": "draining",
              "restart_requested": True, "dispatch_paused": True,
              "dispatch_pause_reasons": ["restart"], "dispatch_paused_since": since}
    (home / "gateway_state.json").write_text(json.dumps(record), encoding="utf-8")


def _dead_pid() -> int:
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _dispatch(*, force=False):
    args = argparse.Namespace(dry_run=True, max=None, force=force,
                              failure_limit=kbd.DEFAULT_FAILURE_LIMIT, json=False)
    assert kanban_ops._cmd_dispatch(args) == 0


def test_a_live_gateway_restart_pause_holds_the_cli_pass(kanban_home, capsys):
    _write_state(kanban_home, pid=os.getpid(), start_time=get_process_start_time(os.getpid()))
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="queued during the restart", assignee="worker")

    _dispatch()

    out = capsys.readouterr()
    assert f"dispatch paused (gateway restart pending since 2025-12-06T05:46:40Z, pid {os.getpid()})" in out.err
    assert tid not in out.out
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "ready"

    _dispatch(force=True)
    out = capsys.readouterr()
    assert "dispatch paused" not in out.err
    assert tid in out.out


@pytest.mark.parametrize("stale", ["dead_pid", "recycled_pid"])
def test_a_stale_state_file_does_not_hold_dispatch(kanban_home, capsys, stale):
    if stale == "dead_pid":
        _write_state(kanban_home, pid=_dead_pid(), start_time=None)
    else:
        live_start = get_process_start_time(os.getpid())
        if live_start is None:
            pytest.skip("this host does not report process start times")
        _write_state(kanban_home, pid=os.getpid(), start_time=live_start + 1)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="normal day", assignee="worker")

    _dispatch()

    out = capsys.readouterr()
    assert "dispatch paused" not in out.err
    assert tid in out.out


def test_an_unreadable_state_file_is_not_a_pause(kanban_home, capsys):
    (kanban_home / "gateway_state.json").write_bytes(b"\xff\xfe not json")
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="normal day", assignee="worker")

    _dispatch()

    assert tid in capsys.readouterr().out


def test_the_standalone_daemon_holds_spawning_while_the_gateway_restart_is_pending(kanban_home, monkeypatch):
    _write_state(kanban_home, pid=os.getpid(), start_time=get_process_start_time(os.getpid()))
    seen = []
    real = kbd.dispatch_once

    def spy(conn, **kwargs):
        seen.append(kwargs.get("max_spawn"))
        return real(conn, dry_run=True, **{k: v for k, v in kwargs.items() if k != "dry_run"})

    monkeypatch.setattr(kbd, "dispatch_once", spy)
    stop = threading.Event()
    kbd.run_daemon(interval=0.01, stop_event=stop, on_tick=lambda _res: stop.set())
    assert seen == [0]

    (kanban_home / "gateway_state.json").unlink()  # the relaunched gateway: no pause
    stop.clear()
    kbd.run_daemon(interval=0.01, stop_event=stop, on_tick=lambda _res: stop.set())
    assert seen == [0, None]
