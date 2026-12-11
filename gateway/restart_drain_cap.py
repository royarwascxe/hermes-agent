"""The restart drain cap: interrupt live managed kanban turns so a pending restart can land.

After ``kanban.restart_drain_cap_min`` of paused dispatch with the restart still pending
(``gateway/kanban_watchers_dispatcher.py`` ``DispatchPauseMonitor``), only managed Kanban card
attempts are interrupted; chat turns, cron and everything else are still waited for.

The path mirrors the rate-limit requeue, one hop per layer:

1. :func:`live_kanban_turns` walks every served authority (every profile of a multiplexed gateway)
   for live managed workers that carry a card (``ManagedWorker.kanban_card``, set from the
   policy's ``kanban_json`` when the worker spawns).
2. :func:`interrupt_kanban_turns` sends each the ordinary cooperative Stop
   (``run_runtime._stop_managed_worker``) with ``RESTART_DRAIN_CAP_STOP_CAUSE``: no
   ``reclaim_task``, no kill. The worker interrupts its turn and settles ``interrupted``.
3. The owner sees that cause on the settled result (``_with_stop_cause``) and appends the
   attempt's ``worker_result`` with ``KANBAN_RESTART_RECLAIM_EXIT_CODE``
   (``session_kanban.record_restart_reclaim``).
4. The crash sweep books that code ``restart_reclaimed``: back to its source phase, no failure
   charged, a ``reclaimed`` event with ``reason: restart_drain_cap``; a card's 2nd such reclaim
   (since its last unblock) blocks it instead (``kanban_owner_recovery.restart_reclaim_status``).

Profile scope: enumeration reads in-memory registries and a Stop is a pipe write to the worker
process, so neither touches a profile's home, secrets or env; the board write in step 3 runs in
the owning authority's own turn task and uses the absolute board path the policy froze.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from gateway.run_runtime import _stop_managed_worker
from gateway.session_authorities import all_authorities
from gateway.session_kanban import RESTART_DRAIN_CAP_STOP_CAUSE
from gateway.session_runtime_workers import _authority_profile_name


@dataclass(frozen=True)
class KanbanTurn:
    """One live managed card attempt in this gateway."""

    profile: Optional[str]
    board: Optional[str]
    task_id: Optional[str]
    run_id: Optional[int]
    session_id: str


def _live_kanban_workers(runner):
    for authority in all_authorities(runner):
        profile = _authority_profile_name(runner, authority)
        for sid, worker in list(getattr(authority, "_managed_workers", {}).items()):
            card = getattr(worker, "kanban_card", None)
            if card is None or worker.closed.is_set():
                continue
            yield KanbanTurn(profile, card.get("board"), card.get("task_id"), card.get("run_id"), sid), worker


def live_kanban_turns(runner) -> list[KanbanTurn]:
    """Every live managed Kanban card attempt across every served profile."""
    return [turn for turn, _worker in _live_kanban_workers(runner)]


def interrupt_kanban_turns(runner) -> list[KanbanTurn]:
    """Stop every live managed card attempt with the restart drain cap's cause; the turns signalled
    now (one already stopping, by a user or an earlier pass, is not signalled again)."""
    return [turn for turn, worker in _live_kanban_workers(runner)
            if _stop_managed_worker(worker, RESTART_DRAIN_CAP_STOP_CAUSE)]
