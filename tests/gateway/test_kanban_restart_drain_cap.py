"""The restart drain cap interrupts only managed kanban turns, and they are requeued uncharged.

After ``kanban.restart_drain_cap_min`` of paused dispatch with the restart still pending, the
dispatcher stops every live managed Kanban card attempt (every profile of a multiplexed gateway)
with the ordinary cooperative Stop and a dedicated cause; chat turns and everything else are still
waited for, and spawning never resumes while the restart is pending. The owner books the cause on
the attempt's record (``KANBAN_RESTART_RECLAIM_EXIT_CODE``) so the crash sweep requeues the card
with no failure charged, never a 130 crash.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import kanban_watchers_dispatcher as kwd
from gateway.dispatch_pause import add_dispatch_pause, dispatch_pause_state, spawn_allowed
from gateway.restart_drain_cap import interrupt_kanban_turns, live_kanban_turns
from gateway.session_contract import SessionActor, SessionRef
from gateway.session_kanban import RESTART_DRAIN_CAP_STOP_CAUSE
from gateway.session_managed_worker import ManagedWorker
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


def _worker(pid: int, card=None) -> ManagedWorker:
    worker = ManagedWorker(SimpleNamespace(pid=pid))
    worker.kanban_card = card
    return worker


class _Authority:
    def __init__(self, profile_id: str, workers: dict) -> None:
        self.profile_id = profile_id
        self._managed_workers = workers
        self.sessions = {}


class _CapRunner:
    """What the pause monitor reads: pause reasons, the served authorities and the live work."""

    def __init__(self, authorities: list, *, chat_turn: bool = True) -> None:
        self.session_authorities = authorities
        self.chat_turn = chat_turn

    def _describe_active_work(self) -> list[dict]:
        units = [{"kind": "chat", "session": "agent:main:telegram:dm:1"}] if self.chat_turn else []
        for authority in self.session_authorities:
            units += [{"kind": "managed", "session": sid} for sid, w in authority._managed_workers.items()
                      if not w.closed.is_set()]
        return units


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_the_cap_interrupts_only_managed_kanban_turns_on_every_profile(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=kwd.logger.name)
    monkeypatch.setattr(kwd, "_idle", lambda runner: False)  # a chat turn still holds the restart
    card_a, card_b = _worker(101, {"board": "default", "task_id": "t_a", "run_id": 1}), \
        _worker(102, {"board": "ops", "task_id": "t_b", "run_id": 7})
    chat = _worker(103)
    runner = _CapRunner([_Authority(str(tmp_path / "default"), {"s-card-a": card_a, "s-chat": chat}),
                         _Authority(str(tmp_path / "profiles" / "beta"), {"s-card-b": card_b})])
    assert {t.task_id for t in live_kanban_turns(runner)} == {"t_a", "t_b"}
    add_dispatch_pause(runner, "restart")
    since = dispatch_pause_state(runner)[1]
    monitor = kwd.DispatchPauseMonitor(45)

    assert monitor.observe(runner, now=since + 44 * 60) is True
    assert not card_a.stop.is_set() and not _warnings(caplog)  # before the cap: nothing interrupted

    assert monitor.observe(runner, now=since + 45 * 60) is True
    for card in (card_a, card_b):
        assert card.stop.is_set() and card.stop_cause == RESTART_DRAIN_CAP_STOP_CAUSE
        assert card.commands.get_nowait() == {"type": "stop"}  # the ordinary cooperative Stop
    assert not chat.stop.is_set() and chat.stop_cause is None and chat.commands.empty()
    assert _warnings(caplog) == [
        "kanban dispatcher: restart drain cap (45 min) hit; interrupting managed kanban runs: t_a, t_b; "
        "still waiting on: chat(session=agent:main:telegram:dm:1); managed(session=s-chat)"]

    # Still pending because of the chat turn: spawning stays paused, no second interruption, and a
    # warning with what is left every 10 minutes (never silent).
    caplog.clear()
    for minutes in (46, 50, 54):
        assert monitor.observe(runner, now=since + minutes * 60) is True
    assert spawn_allowed(runner) is False and not _warnings(caplog)
    assert monitor.observe(runner, now=since + 55 * 60) is True
    assert monitor.observe(runner, now=since + 60 * 60) is True
    assert monitor.observe(runner, now=since + 65 * 60) is True
    assert [w.split("; spawning")[0] for w in _warnings(caplog)] == [
        "kanban dispatcher: restart still pending 10 min after the restart drain cap (45 min)",
        "kanban dispatcher: restart still pending 20 min after the restart drain cap (45 min)"]
    assert "still waiting on: chat(session=agent:main:telegram:dm:1)" in _warnings(caplog)[-1]


def test_a_kanban_turn_that_appears_after_the_cap_is_interrupted_too(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger=kwd.logger.name)
    monkeypatch.setattr(kwd, "_idle", lambda runner: False)
    authority = _Authority(str(tmp_path), {})
    runner = _CapRunner([authority])
    add_dispatch_pause(runner, "restart")
    since = dispatch_pause_state(runner)[1]
    monitor = kwd.DispatchPauseMonitor(45)
    assert monitor.observe(runner, now=since + 45 * 60) is True
    assert "interrupting managed kanban runs: none" in _warnings(caplog)[0]

    late = _worker(201, {"board": "default", "task_id": "t_late", "run_id": 3})  # was mid-spawn at the cap
    authority._managed_workers["s-late"] = late
    assert monitor.observe(runner, now=since + 46 * 60) is True
    assert late.stop_cause == RESTART_DRAIN_CAP_STOP_CAUSE
    assert "interrupting managed kanban runs: t_late" in _warnings(caplog)[-1]


def test_an_idle_gateway_at_the_cap_interrupts_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(kwd, "_idle", lambda runner: True)
    card = _worker(301, {"board": "default", "task_id": "t_x", "run_id": 1})
    runner = _CapRunner([_Authority(str(tmp_path), {"s": card})], chat_turn=False)
    add_dispatch_pause(runner, "restart")
    since = dispatch_pause_state(runner)[1]
    assert kwd.DispatchPauseMonitor(45).observe(runner, now=since + 90 * 60) is True
    assert not card.stop.is_set()


# A real managed child speaking the frame protocol: on Stop it settles interrupted, like the agent.
CHILD = """import json, os, sys, psutil
from hermes_cli.process_identity import worker_birth
me = psutil.Process()
out = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0)
def send(frame):
    out.write((json.dumps(frame) + '\\n').encode())
send({'type': 'hello', 'pid': me.pid, 'birth': worker_birth(me), 'ancestors': [p.pid for p in me.parents()[:3]]})
for line in sys.stdin.buffer:
    frame = json.loads(line)
    if frame == {'type': 'stop'}:
        send({'type': 'result', 'result': {'final_response': '', 'model': 'm', 'interrupted': True}})
    elif frame == {'type': 'finish'}:
        send({'type': 'finished'})
        break
"""


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


@pytest.mark.platforms("linux")
def test_an_interrupted_card_is_requeued_with_no_failure_charged(tmp_path, monkeypatch):
    from gateway import session_managed_worker as managed
    from gateway.session_authority import LiveSession, SessionAuthority, admission_row
    from gateway.session_contract import Submission
    from gateway.session_policy import build_policy
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    host = kb._claimer_id().split(":", 1)[0]
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="long card", assignee="w")
        task = kb.claim_task(conn, tid, claimer=f"{host}:owner")
        kbd._set_worker_pid(conn, tid, _dead_pid())  # the submitter: gone once its receipt settled
        conn.execute("UPDATE tasks SET consecutive_failures = 1 WHERE id = ?", (tid,))
        interpreter = _dead_pid()
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "worker_bound", {"pid": interpreter, "claim_lock": task.claim_lock,
                             "started_at": "x"}, run_id=task.current_run_id)
            # What the worker itself records for its interrupted turn, knowing no cause: 130.
            kb._append_event(conn, tid, "worker_result", {"pid": interpreter, "claim_lock": task.claim_lock,
                             "exit_code": 130, "last_output": "was mid-sleep"}, run_id=task.current_run_id)

    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "s", "test")
    runner = SimpleNamespace(_draining=False, _cached_agent_for=lambda route: None,
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id="owned", instance_id="i",
                                 epoch=db.runtime.begin_epoch(instance_id="i"),
                                 persistence=open_persistence(profile_scope(home=tmp_path)))
    runner.session_authority = authority
    authority.sessions["s"] = LiveSession(SimpleNamespace(platform=None, user_id="human", chat_id="c"), "route")
    actor = SessionActor("human", "owned", frozenset({"session:submit", "session:control"}), "cli")
    ref = SessionRef("owned", "s")
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)

    class Child(subprocess.Popen):
        def __init__(self, args, **kw):
            super().__init__([sys.executable, "-c", CHILD], **kw)
    monkeypatch.setattr(managed.subprocess, "Popen", Child)
    context = {"board": "default", "task_id": tid, "run_id": task.current_run_id,
               "claim_lock": task.claim_lock, "db": str(kb.kanban_db_path())}
    policy = replace(build_policy({"cwd": str(tmp_path), "model": "m"}, {}, profile_terminal=False),
                     kanban_json=json.dumps(context))

    async def scenario():
        await authority.submit(actor, Submission("turn", ref, {"text": "go"}, "queue"))
        row = admission_row(db.admissions.claim(epoch=authority.epoch, session_id="s"))
        authority._stamp_claim(ref, authority.sessions["s"], row)
        turn = asyncio.ensure_future(managed.execute_managed(authority, ref, row, policy))
        async with asyncio.timeout(30):
            while (worker := getattr(authority, "_managed_workers", {}).get("s")) is None or not worker.writer.is_alive():
                await asyncio.sleep(0.05)  # bootstrapped: the card's turn is running
            assert [(t.board, t.task_id, t.run_id, t.session_id) for t in interrupt_kanban_turns(runner)] == [
                ("default", tid, task.current_run_id, "s")]
            await turn
        return row
    with db, authority.persistence:
        row = asyncio.run(scenario())
    settled = authority.pending_results[row["admission_id"]]["result"]
    assert settled["interrupted"] is True and settled["interrupt_message"] == RESTART_DRAIN_CAP_STOP_CAUSE

    with kbc.connect() as conn:
        result = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='worker_result' ORDER BY id DESC LIMIT 1",
            (tid,)).fetchone()[0])
        assert (result["exit_code"], result["pid"]) == (kb.KANBAN_RESTART_RECLAIM_EXIT_CODE, interpreter)
        crashed = kbd.detect_crashed_workers(conn)
        after = kb.get_task(conn, tid)
        run = conn.execute("SELECT outcome FROM task_runs WHERE id=?", (task.current_run_id,)).fetchone()[0]
        reclaimed = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='reclaimed' ORDER BY id DESC LIMIT 1",
            (tid,)).fetchone()[0])
    assert tid not in crashed
    assert after.status == "ready" and run == "reclaimed"
    assert after.consecutive_failures == 1  # neither charged nor reset
    assert reclaimed["reason"] == "restart_drain_cap" and reclaimed["restart_reclaims"] == 1
