"""A pending graceful restart pauses the embedded kanban dispatcher.

A restart waits for the gateway to go idle, and every kanban run the dispatcher spawned is a turn
the gateway then has to finish: a dispatcher that kept spawning held a restart open for 3h+. While
any pause reason is set a tick still reaps, reclaims and promotes but spawns no ready or review
run; the relaunched process (no reasons) spawns the same card. These drive the real watcher loop
against a real board and config.yaml; only the worker process spawn is recorded instead of run.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import kanban_watchers as kw
from gateway import status
from gateway import kanban_watchers_dispatcher as kwd
from gateway.dispatch_pause import (
    DEFAULT_RESTART_DRAIN_CAP_MIN, add_dispatch_pause, dispatch_pause_state, drop_dispatch_pause,
    restart_drain_cap_min,
)
from gateway.restart_when_idle import cancel_update_pause, request_restart, request_service_restart
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.config import load_config

_PAUSED = "kanban dispatcher: dispatch paused: restart pending since"
_RESUMED = "kanban dispatcher: dispatch resumed (restart pause cleared)"


@pytest.fixture
def board(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (home / "config.yaml").write_text("kanban:\n  dispatch_interval_seconds: 1\n", encoding="utf-8")
    kb.init_db()
    import hermes_cli.profiles as profmod
    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda *a, **k: "unknown")
    spawned: list[str] = []
    monkeypatch.setattr(kbd, "_default_spawn", lambda task, workspace, *, board=None: spawned.append(task.id))
    reclaim_phases: list[int] = []
    real_reclaim = kbd._run_reclaim_phase

    def _counting_reclaim(*args, **kwargs):
        reclaim_phases.append(1)
        return real_reclaim(*args, **kwargs)

    monkeypatch.setattr(kbd, "_run_reclaim_phase", _counting_reclaim)
    return {"home": home, "spawned": spawned, "reclaim_phases": reclaim_phases}


def _write_config(home: Path, text: str) -> None:
    (home / "config.yaml").write_text(text, encoding="utf-8")


def _drive(monkeypatch, runner, *, ticks: int, auto_decompose: bool = False, on_decompose=None,
           after_board=None) -> dict:
    """Run the real dispatcher loop for ``ticks`` ticks; returns what the dispatcher was asked.
    ``on_decompose`` / ``after_board(slug)`` run inside the tick (a restart requested mid-tick)."""
    seen = {"overrides": [], "decompose": 0, "settings_max_spawn": []}

    class _Recording(kwd._KanbanDispatcher):
        def auto_decompose_tick(self, auto_decompose_per_tick):
            seen["decompose"] += 1
            if on_decompose is not None:
                on_decompose()
            return 0

        def tick_once_for_board(self, slug, max_spawn_override=None, **gate):
            out = super().tick_once_for_board(slug, max_spawn_override, **gate)
            if after_board is not None:
                after_board(slug)
            return out

        def tick_once(self, max_spawn_override=None, spawn_gate=None):
            seen["overrides"].append(max_spawn_override)
            if len(seen["overrides"]) >= ticks:  # before the tick: a raising tick must not loop forever
                runner._running = False
            out = super().tick_once(max_spawn_override, **({"spawn_gate": spawn_gate} if spawn_gate else {}))
            seen["settings_max_spawn"].append(self.settings.max_spawn)
            return out

    monkeypatch.setattr(kw, "_KanbanDispatcher", _Recording)
    monkeypatch.setattr(kw, "_kanban_dispatch_allowed", lambda: True)
    monkeypatch.setattr(kw, "_resolve_auto_decompose_settings", lambda _lc: (auto_decompose, 3))
    real_sleep = asyncio.sleep
    monkeypatch.setattr(kw.asyncio, "sleep", lambda _s: real_sleep(0))
    kanban_cfg = load_config().get("kanban", {})
    runner._running = True
    runner._kanban_dispatcher_boot = lambda: (load_config, kb, kanban_cfg)
    runner._release_kanban_dispatcher_lock = lambda: None

    async def _no_wait(interval):
        return None

    runner._sleep_between_ticks = _no_wait
    asyncio.run(runner._kanban_dispatcher_watcher())
    return seen


def _bare_runner() -> GatewayRunner:
    return GatewayRunner.__new__(GatewayRunner)


def _messages(caplog, text: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if text in r.getMessage()]


def test_a_pending_restart_spawns_nothing_and_the_relaunched_gateway_spawns_the_card(board, monkeypatch, caplog):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="queued before the restart", assignee="worker")
    caplog.set_level(logging.INFO, logger=kwd.logger.name)

    runner = _bare_runner()
    add_dispatch_pause(runner, "restart")
    seen = _drive(monkeypatch, runner, ticks=3, auto_decompose=True)

    assert seen["overrides"] == [0, 0, 0]
    assert board["spawned"] == []
    assert len(board["reclaim_phases"]) == 3  # reap/reclaim/promote still ran every tick
    assert seen["decompose"] == 0  # auto-decompose starts aux LLM work: skipped while paused
    paused = _messages(caplog, _PAUSED)
    assert len(paused) == 1, paused  # once, not every tick
    assert "(reasons: restart); running workers finish, no new kanban or review runs" in paused[0]
    assert not _messages(caplog, "kanban dispatcher stuck")
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "ready"

    # The relaunched process starts with no pause reasons: the same card spawns.
    seen = _drive(monkeypatch, _bare_runner(), ticks=1, auto_decompose=True)
    assert seen["overrides"] == [None]
    assert seen["decompose"] == 1
    assert board["spawned"] == [tid]


def test_review_runs_do_not_spawn_while_a_restart_is_pending(board, monkeypatch):
    _write_config(board["home"], "kanban:\n  dispatch_interval_seconds: 1\n  review_dispatch: true\n")
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="awaiting review", assignee="reviewer")
        claimed = kb.claim_task(conn, tid)
        assert kb.request_review(conn, tid, summary="done", expected_run_id=claimed.current_run_id)

    runner = _bare_runner()
    add_dispatch_pause(runner, "update")
    _drive(monkeypatch, runner, ticks=2)
    assert board["spawned"] == []
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "review"

    _drive(monkeypatch, _bare_runner(), ticks=1)
    assert board["spawned"] == [tid]


def test_lifting_the_pause_never_lifts_a_configured_max_spawn_zero(board, monkeypatch, caplog):
    _write_config(board["home"], "kanban:\n  dispatch_interval_seconds: 1\n  max_spawn: 0\n")
    with kbc.connect() as conn:
        kb.create_task(conn, title="held by config", assignee="worker")
    caplog.set_level(logging.INFO, logger=kwd.logger.name)

    runner = _bare_runner()
    add_dispatch_pause(runner, "restart")
    seen = _drive(monkeypatch, runner, ticks=1)
    drop_dispatch_pause(runner, "restart")
    seen_after = _drive(monkeypatch, runner, ticks=2)

    assert seen["settings_max_spawn"] == [0] and seen_after["settings_max_spawn"] == [0, 0]
    assert seen_after["overrides"] == [None, None]  # no override: the configured cap applies
    assert board["spawned"] == []


class _WaitingRunner:
    """The attributes ``restart_when_idle`` and the pause monitor read; one live chat turn."""

    def __init__(self, *, active: int = 1) -> None:
        self._active = active
        self._restart_task_started = self._restart_requested = False
        self._restart_detached = self._restart_via_service = False
        self._restart_task = self._restart_force_event = self._stop_task = None
        self._draining = self._external_drain_active = False
        self._restart_after_turn_timeout = 1800.0
        self._restart_drain_timeout = self._cron_drain_timeout = 30.0
        self.config = SimpleNamespace(multiplex_profiles=False)

    def _awaitable_work_count(self) -> int:
        return self._active

    def _describe_active_work(self) -> list[dict]:
        return [{"kind": "chat", "session": "agent:default:local:dm:1"}] if self._active else []

    def _serving_state(self) -> str:
        return "running"

    def _scale_to_zero_status(self, state: str, _err_msg: str) -> None:
        pass

    async def stop(self, **_kwargs) -> None:
        pass


@pytest.mark.asyncio
async def test_pause_reasons_are_a_set_across_restart_and_update(caplog):
    caplog.set_level(logging.INFO, logger=kwd.logger.name)
    monitor = kwd.DispatchPauseMonitor(DEFAULT_RESTART_DRAIN_CAP_MIN)

    # SIGUSR1 restart pending, then an update pause adopts it, then the update is cancelled.
    runner = _WaitingRunner()
    assert request_restart(runner, detached=False, via_service=True)
    assert request_service_restart(runner)
    assert dispatch_pause_state(runner)[0] == {"restart", "update"}
    assert monitor.observe(runner) is True
    assert cancel_update_pause(runner) == {"cancelled": False, "plan_restored": True}
    assert dispatch_pause_state(runner)[0] == {"restart"}
    assert monitor.observe(runner) is True  # the restart is still pending
    assert not _messages(caplog, _RESUMED)
    runner._restart_task.cancel()

    # An update pause alone, then cancelled: the next tick spawns again and says so once.
    runner = _WaitingRunner()
    assert request_service_restart(runner)
    assert monitor.observe(runner) is True
    assert cancel_update_pause(runner) == {"cancelled": True, "plan_restored": False}
    assert dispatch_pause_state(runner) == (set(), None)
    assert monitor.observe(runner) is False
    assert monitor.observe(runner) is False
    assert len(_messages(caplog, _RESUMED)) == 1
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_the_pause_is_published_for_out_of_gateway_dispatchers(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = _WaitingRunner()
    assert request_service_restart(runner)
    status.flush_runtime_status(timeout=5.0)
    record = status.read_runtime_status()
    assert record["dispatch_paused"] is True
    assert record["dispatch_pause_reasons"] == ["restart", "update"]
    assert record["dispatch_paused_since"] == dispatch_pause_state(runner)[1]

    assert cancel_update_pause(runner)["cancelled"]
    status.flush_runtime_status(timeout=5.0)
    record = status.read_runtime_status()
    assert (record["dispatch_paused"], record["dispatch_pause_reasons"], record["dispatch_paused_since"]) == (
        False, [], None)
    await asyncio.sleep(0)


def test_restart_drain_cap_min_reads_from_config_yaml(tmp_path, monkeypatch, caplog):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert restart_drain_cap_min(load_config().get("kanban", {})) == DEFAULT_RESTART_DRAIN_CAP_MIN

    _write_config(home, "kanban:\n  restart_drain_cap_min: 10\n")
    assert restart_drain_cap_min(load_config().get("kanban", {})) == 10

    for bad in ("0", "'ten'", "true", "2.5"):
        _write_config(home, f"kanban:\n  restart_drain_cap_min: {bad}\n")
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="gateway.run"):
            assert restart_drain_cap_min(load_config().get("kanban", {})) == DEFAULT_RESTART_DRAIN_CAP_MIN
        assert len(caplog.records) == 1, bad


# The pause is decided at the spawn boundary, not once per tick: a restart requested after the
# tick's sample (during auto-decompose, between boards, between the ready and review lanes) must
# hold every later spawn of that same tick.

def test_a_restart_requested_during_auto_decompose_spawns_nothing_that_tick(board, monkeypatch):
    with kbc.connect() as conn:
        kb.create_task(conn, title="queued", assignee="worker")
    runner = _bare_runner()

    seen = _drive(monkeypatch, runner, ticks=1, auto_decompose=True,
                  on_decompose=lambda: add_dispatch_pause(runner, "restart"))

    assert seen["decompose"] == 1 and seen["overrides"] == [None]  # the tick sampled "not paused"
    assert board["spawned"] == []


def test_a_restart_requested_between_boards_holds_the_next_board(board, monkeypatch):
    from hermes_cli import kanban_db_boards as kbb
    kbb.create_board("second")
    with kbc.connect() as conn:
        first = kb.create_task(conn, title="board one", assignee="worker")
    with kbc.connect(board="second") as conn:
        second = kb.create_task(conn, title="board two", assignee="worker")
    runner = _bare_runner()

    def restart_after_first(slug):
        if slug == kb.DEFAULT_BOARD:
            add_dispatch_pause(runner, "restart")

    _drive(monkeypatch, runner, ticks=1, after_board=restart_after_first)

    assert board["spawned"] == [first]
    with kbc.connect(board="second") as conn:
        assert kb.get_task(conn, second).status == "ready"  # never claimed: no claim to unwind


def test_a_restart_requested_between_the_ready_and_review_lanes_holds_the_review_spawn(board, monkeypatch):
    _write_config(board["home"], "kanban:\n  dispatch_interval_seconds: 1\n  review_dispatch: true\n")
    with kbc.connect() as conn:
        ready = kb.create_task(conn, title="ready work", assignee="worker")
        review = kb.create_task(conn, title="awaiting review", assignee="reviewer")
        claimed = kb.claim_task(conn, review)
        assert kb.request_review(conn, review, summary="done", expected_run_id=claimed.current_run_id)
    runner = _bare_runner()

    def spawn_then_restart(task, workspace, *, board=None):
        board_spawned.append(task.id)
        add_dispatch_pause(runner, "restart")  # the restart lands while the ready spawn runs

    board_spawned = board["spawned"]
    monkeypatch.setattr(kbd, "_default_spawn", spawn_then_restart)
    _drive(monkeypatch, runner, ticks=1)

    assert board_spawned == [ready]
    with kbc.connect() as conn:
        assert kb.get_task(conn, review).status == "review"
