"""The crash sweep books a restart drain cap interruption as a neutral requeue, never a failure.

The gateway's owner appends ``KANBAN_RESTART_RECLAIM_EXIT_CODE`` to a managed card attempt it
interrupted for a pending restart (``session_kanban.record_restart_reclaim``). The sweep sends the
card back to its source phase with a ``reclaimed`` event naming the reason, leaves the failure
counter alone (neither charged nor reset), and blocks the card on its 2nd such reclaim since its
last unblock. A turn interrupted for any other reason keeps exit 130 and is a charged crash.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.session_kanban import RESTART_DRAIN_CAP_STOP_CAUSE, record_restart_reclaim, restart_reclaimed
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def conn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    with kbc.connect() as c:
        yield c


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def _interrupted_attempt(conn, tid, *, failures=1):
    """A managed attempt whose worker recorded 130 for its interrupted turn; returns (task, policy)."""
    host = kb._claimer_id().split(":", 1)[0]
    task = kb.claim_task(conn, tid, claimer=f"{host}:owner")
    assert task is not None
    kbd._set_worker_pid(conn, tid, _dead_pid())
    conn.execute("UPDATE tasks SET consecutive_failures = ? WHERE id = ?", (failures, tid))
    interpreter = _dead_pid()
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "worker_bound", {"pid": interpreter, "claim_lock": task.claim_lock,
                         "started_at": "x"}, run_id=task.current_run_id)
        kb._append_event(conn, tid, "worker_result", {"pid": interpreter, "claim_lock": task.claim_lock,
                         "exit_code": 130, "last_output": ""}, run_id=task.current_run_id)
    policy = SimpleNamespace(kanban_json=json.dumps({
        "board": "default", "task_id": tid, "run_id": task.current_run_id, "claim_lock": task.claim_lock,
        "db": str(kb.kanban_db_path())}))
    return task, policy


def _latest(conn, tid, kind) -> dict:
    row = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND kind=? ORDER BY id DESC LIMIT 1",
                       (tid, kind)).fetchone()
    return json.loads(row[0]) if row else {}


def _failures(conn, tid) -> int:
    return conn.execute("SELECT consecutive_failures FROM tasks WHERE id=?", (tid,)).fetchone()[0]


def test_a_restart_reclaim_requeues_the_card_without_charging_or_resetting_a_failure(conn):
    tid = kb.create_task(conn, title="long card", assignee="w")
    task, policy = _interrupted_attempt(conn, tid, failures=1)

    assert record_restart_reclaim(policy) is True
    crashed = kbd.detect_crashed_workers(conn)

    assert tid not in crashed
    assert kb.get_task(conn, tid).status == "ready"
    assert _failures(conn, tid) == 1
    run = conn.execute("SELECT outcome, error FROM task_runs WHERE id=?", (task.current_run_id,)).fetchone()
    assert run[0] == "reclaimed" and "restart drain cap" in run[1]
    event = _latest(conn, tid, "reclaimed")
    assert event["reason"] == "restart_drain_cap" and event["restart_reclaims"] == 1
    assert not _latest(conn, tid, "crashed") and not _latest(conn, tid, "gave_up")
    # Not a quota/auth wall either: the card is respawnable once spawning resumes.
    assert kbd.check_respawn_guard(conn, tid) is None


def test_the_second_restart_reclaim_blocks_the_card_until_an_unblock(conn):
    tid = kb.create_task(conn, title="holds every restart", assignee="w")
    _task, policy = _interrupted_attempt(conn, tid, failures=0)
    assert record_restart_reclaim(policy)
    kbd.detect_crashed_workers(conn)
    assert kb.get_task(conn, tid).status == "ready"

    _task, policy = _interrupted_attempt(conn, tid, failures=0)
    assert record_restart_reclaim(policy)
    kbd.detect_crashed_workers(conn)

    assert kb.get_task(conn, tid).status == "blocked"
    assert _failures(conn, tid) == 0
    blocked = _latest(conn, tid, "blocked")
    assert "restart drain cap" in blocked["reason"] and "reclaimed twice" in blocked["reason"]
    assert blocked["restart_reclaims"] == 2
    kb.recompute_ready(conn)
    assert kb.get_task(conn, tid).status == "blocked"  # sticky: only an operator releases it

    # An unblock is a fresh budget: the next restart reclaim requeues again.
    assert kb.unblock_task(conn, tid)
    _task, policy = _interrupted_attempt(conn, tid, failures=0)
    assert record_restart_reclaim(policy)
    kbd.detect_crashed_workers(conn)
    assert kb.get_task(conn, tid).status == "ready"


def test_a_turn_interrupted_for_any_other_reason_is_still_a_charged_130_crash(conn):
    tid = kb.create_task(conn, title="stopped by a user", assignee="w")
    task, policy = _interrupted_attempt(conn, tid, failures=0)
    # A user's Stop, or a restart's own stop, carries no drain-cap cause: the owner books nothing.
    assert not restart_reclaimed(policy, {"interrupted": True})
    assert not restart_reclaimed(policy, {"interrupted": True, "interrupt_message": "Gateway restarting"})

    crashed = kbd.detect_crashed_workers(conn)

    assert tid in crashed
    run = conn.execute("SELECT outcome FROM task_runs WHERE id=?", (task.current_run_id,)).fetchone()[0]
    assert run == "crashed"
    assert _latest(conn, tid, "crashed")["exit_code"] == 130
    assert _failures(conn, tid) == 1


def test_only_a_card_attempt_carries_the_restart_reclaim(conn):
    chat = SimpleNamespace(kanban_json=None)
    assert not restart_reclaimed(chat, {"interrupted": True, "interrupt_message": RESTART_DRAIN_CAP_STOP_CAUSE})
    card = SimpleNamespace(kanban_json="{}")
    assert restart_reclaimed(card, {"interrupted": True, "interrupt_message": RESTART_DRAIN_CAP_STOP_CAUSE})
    assert not restart_reclaimed(card, {"interrupted": False, "interrupt_message": RESTART_DRAIN_CAP_STOP_CAUSE})


def test_the_owner_note_is_dropped_once_the_card_moved_past_the_run(conn):
    tid = kb.create_task(conn, title="finished under the stop", assignee="w")
    task, policy = _interrupted_attempt(conn, tid)
    assert kb.complete_task(conn, tid, summary="done anyway", expected_run_id=task.current_run_id)

    assert record_restart_reclaim(policy) is False
    assert _latest(conn, tid, "worker_result")["exit_code"] == 130
