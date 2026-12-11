"""``hermes kanban dispatch`` and the standalone daemon hold spawning while a gateway restart is pending.

The gateway publishes its restart pause in ``gateway_state.json``. A dispatch pass outside the
gateway that ignored it spawned workers whose turns the waiting gateway then had to run, so the
restart never found an idle moment. Only a provably live writer counts: the record must carry
both its pid and its process start time, and the live process must report that same start time.
Anything the reader cannot verify (pid only, a recycled pid, a host with no start times, a bad
shape) is not a pause; a bad ``dispatch_paused_since`` with a verified writer is a pause "since
unknown", never a traceback.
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


def _record(*, pid, start_time, since=1_765_000_000.0) -> dict:
    return {"pid": pid, "start_time": start_time, "kind": "hermes-gateway", "gateway_state": "draining",
            "restart_requested": True, "dispatch_paused": True,
            "dispatch_pause_reasons": ["restart"], "dispatch_paused_since": since}


def _write_state(home: Path, *, pid: int, start_time, since=1_765_000_000.0) -> None:
    (home / "gateway_state.json").write_text(json.dumps(_record(pid=pid, start_time=start_time, since=since)),
                                             encoding="utf-8")


def _live_start() -> int:
    start = get_process_start_time(os.getpid())
    if start is None:
        pytest.skip("this host does not report process start times")
    return start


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


@pytest.mark.parametrize("stale", ["dead_pid", "recycled_pid", "pid_only"])
def test_a_stale_or_unverifiable_state_file_does_not_hold_dispatch(kanban_home, capsys, stale):
    if stale == "dead_pid":
        _write_state(kanban_home, pid=_dead_pid(), start_time=_live_start())
    elif stale == "recycled_pid":
        _write_state(kanban_home, pid=os.getpid(), start_time=_live_start() + 1)
    else:  # a live pid but no recorded start time: it may be anyone's process by now
        _write_state(kanban_home, pid=os.getpid(), start_time=None)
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


def test_a_host_that_cannot_report_start_times_never_pauses_out_of_gateway_dispatch(kanban_home, monkeypatch, capsys):
    from gateway import dispatch_pause
    _write_state(kanban_home, pid=os.getpid(), start_time=12345)
    monkeypatch.setattr(dispatch_pause, "get_process_start_time", lambda pid: None)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="normal day", assignee="worker")

    assert dispatch_pause.gateway_restart_pause(kb.kanban_home()) is None
    _dispatch()

    out = capsys.readouterr()
    assert "dispatch paused" not in out.err
    assert tid in out.out


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(restart_requested="yes"),
    lambda r: r.update(restart_requested=None),
    lambda r: r.update(pid=str(r["pid"])),
    lambda r: r.update(pid=True),
    lambda r: r.update(pid=-1),
    lambda r: r.update(start_time=str(r["start_time"])),
    lambda r: r.update(start_time=True),
    lambda r: r.update(start_time=float(r["start_time"]) + 0.5),
], ids=["requested_str", "requested_null", "pid_str", "pid_bool", "pid_negative", "start_str", "start_bool",
        "start_float"])
def test_a_malformed_record_is_not_a_pause(kanban_home, mutate):
    from gateway.dispatch_pause import gateway_restart_pause
    record = _record(pid=os.getpid(), start_time=_live_start())
    mutate(record)
    (kanban_home / "gateway_state.json").write_text(json.dumps(record), encoding="utf-8")
    assert gateway_restart_pause(kb.kanban_home()) is None


@pytest.mark.parametrize("raw", ["[1, 2]", '"paused"', "null", "{}"])
def test_a_record_that_is_not_an_object_is_not_a_pause(kanban_home, raw):
    from gateway.dispatch_pause import gateway_restart_pause
    (kanban_home / "gateway_state.json").write_text(raw, encoding="utf-8")
    assert gateway_restart_pause(kb.kanban_home()) is None


def test_a_missing_state_file_is_not_a_pause(kanban_home):
    from gateway.dispatch_pause import gateway_restart_pause
    assert not (kanban_home / "gateway_state.json").exists()
    assert gateway_restart_pause(kb.kanban_home()) is None


@pytest.mark.parametrize("since", ["yesterday", True, None, -5, 0, 1e30, float("inf"), float("nan"), [1], {"t": 1}],
                         ids=["str", "bool", "null", "negative", "zero", "far_future", "inf", "nan", "list", "dict"])
def test_a_bad_pause_timestamp_from_a_verified_gateway_pauses_since_unknown(kanban_home, capsys, since):
    # json.dumps writes inf/nan as Infinity/NaN, which json.loads reads back as floats: a real file can carry them.
    _write_state(kanban_home, pid=os.getpid(), start_time=_live_start(), since=since)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="queued", assignee="worker")

    _dispatch()  # asserts rc 0: never a traceback

    out = capsys.readouterr()
    assert f"dispatch paused (gateway restart pending since unknown, pid {os.getpid()})" in out.err
    assert tid not in out.out


def test_a_slightly_future_timestamp_within_clock_slack_is_kept(kanban_home):
    import time
    from gateway.dispatch_pause import gateway_restart_pause
    since = time.time() + 60
    _write_state(kanban_home, pid=os.getpid(), start_time=_live_start(), since=since)
    assert gateway_restart_pause(kb.kanban_home()).since == since
