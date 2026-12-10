"""``kanban.max_spawn: 0`` pauses EVERY dispatch path, not just the gateway's.

Operators drain the board for a graceful gateway restart by setting
``kanban.max_spawn: 0``. The embedded dispatcher honoured it, but
``hermes kanban dispatch`` parsed the cap with a ``>= 1`` floor, so 0 fell back
to "unset" = uncapped: a chat turn running ``promote X; dispatch`` spawned
workers mid-drain and the restart never found an idle moment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from gateway import kanban_watchers_dispatcher as kwd
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_ops

_UNSET = object()


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    import hermes_cli.profiles as profmod
    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    return home


def _use_config(monkeypatch, kanban_cfg: dict) -> None:
    import hermes_cli.config as cfgmod
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {"kanban": dict(kanban_cfg)})


def _dispatch(*, max_=None, force=False):
    args = argparse.Namespace(dry_run=True, max=max_, force=force,
                              failure_limit=kbd.DEFAULT_FAILURE_LIMIT, json=False)
    assert kanban_ops._cmd_dispatch(args) == 0


@pytest.mark.parametrize(
    "raw",
    [0, "0", -1, _UNSET, None, 5, True],
    ids=["zero", "string-zero", "minus-one", "unset", "null", "five", "bool"],
)
def test_cli_and_gateway_read_max_spawn_the_same_way(raw):
    """Parity over the operator-facing values: the CLI never spawns where the gateway would not."""
    value = None if raw is _UNSET else raw
    try:
        gateway_cap = kwd._spawn_cap(value)
        gateway_untrusted = False
    except kwd._UntrustedCapRead:
        gateway_cap, gateway_untrusted = None, True

    cli_cap, paused = kbd.resolve_cli_spawn_cap(value, None)

    if gateway_untrusted:
        # The gateway keeps its last good cap; a one-shot CLI pass has none, so it fails closed.
        assert (cli_cap, bool(paused)) == (0, True)
        return
    gateway_paused = gateway_cap is not None and gateway_cap <= 0
    assert bool(paused) == gateway_paused
    assert cli_cap == (0 if gateway_paused else gateway_cap)


@pytest.mark.parametrize("cap", [0, -1])
def test_cli_dispatch_spawns_nothing_while_the_board_is_drained(kanban_home, monkeypatch, capsys, cap):
    _use_config(monkeypatch, {"max_spawn": cap})
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="queued during drain", assignee="worker")

    _dispatch()

    out = capsys.readouterr()
    assert f"dispatch paused (kanban.max_spawn={cap})" in out.err
    assert tid not in out.out
    assert "Spawned:      0" in out.out
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "ready"


def test_review_spawns_share_the_drain_pause(kanban_home, monkeypatch, capsys):
    _use_config(monkeypatch, {"max_spawn": 0, "review_dispatch": True})
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="awaiting review", assignee="reviewer")
        claimed = kb.claim_task(conn, tid)
        assert kb.request_review(conn, tid, summary="done", expected_run_id=claimed.current_run_id)

    _dispatch()

    out = capsys.readouterr()
    assert "dispatch paused" in out.err
    assert tid not in out.out
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "review"


def test_the_drain_beats_cli_max_unless_forced(kanban_home, monkeypatch, capsys):
    _use_config(monkeypatch, {"max_spawn": 0})
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="queued during drain", assignee="worker")

    _dispatch(max_=3)
    out = capsys.readouterr()
    assert "dispatch paused (kanban.max_spawn=0)" in out.err
    assert tid not in out.out

    _dispatch(max_=1, force=True)
    out = capsys.readouterr()
    assert "dispatch paused" not in out.err
    assert tid in out.out


@pytest.mark.parametrize("cfg", [{}, {"max_spawn": None}, {"max_spawn": 4}], ids=["unset", "null", "four"])
def test_an_unpaused_board_still_dispatches(kanban_home, monkeypatch, capsys, cfg):
    _use_config(monkeypatch, cfg)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="normal day", assignee="worker")

    _dispatch()

    out = capsys.readouterr()
    assert "dispatch paused" not in out.err
    assert tid in out.out


def test_a_positive_config_cap_still_yields_to_cli_max():
    assert kbd.resolve_cli_spawn_cap(10, 2) == (2, None)


def test_the_standalone_daemon_reads_the_drain_pause_every_tick(kanban_home, monkeypatch):
    import threading

    import hermes_cli.config as cfgmod
    monkeypatch.setattr(cfgmod, "load_config_readonly", lambda *a, **k: {"kanban": {"max_spawn": 0}})
    seen = []
    real = kbd.dispatch_once

    def spy(conn, **kwargs):
        seen.append(kwargs.get("max_spawn"))
        return real(conn, dry_run=True, **{k: v for k, v in kwargs.items() if k != "dry_run"})

    monkeypatch.setattr(kbd, "dispatch_once", spy)
    stop = threading.Event()
    kbd.run_daemon(interval=0.01, stop_event=stop, on_tick=lambda _res: stop.set())
    assert seen == [0]
