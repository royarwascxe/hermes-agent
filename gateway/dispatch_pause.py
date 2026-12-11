"""Kanban dispatch pause while a graceful restart is pending.

A restart waits for the gateway to go idle (``restart_when_idle``), and each kanban worker the
embedded dispatcher spawns runs its turn inside the gateway, so a dispatcher that kept spawning
held the restart open for hours. While any pause reason is set, each dispatcher tick still reaps,
reclaims, promotes and enforces timeouts, but spawns no ready or review run.

Reasons are a set, so overlapping requests compose: ``"restart"`` (any restart request) and
``"update"`` (the updater's pause-for-update). The state is in-process only: a relaunched gateway
starts with none, so a crash never leaves a stale pause. It never touches ``kanban.max_spawn``:
the tick overrides its cap to 0 and the configured value keeps its own meaning.

The pause is published in ``gateway_state.json`` (``dispatch_paused``, ``dispatch_pause_reasons``,
``dispatch_paused_since``) and :func:`gateway_restart_pause` reads it back for the dispatch paths
outside the gateway (``hermes kanban dispatch``, ``hermes kanban daemon``): their workers' turns
would land in the waiting gateway too. A record only counts while its writer is provably alive: its
``pid`` AND recorded ``start_time`` are present and ``get_process_start_time(pid)`` returns that same
value. A pid-only record, a recycled pid, or a host that cannot report a start time is "not paused":
an unverifiable record must never hold dispatch. The reader validates every field it uses before
anything formats it, never raises, and treats an unreadable or missing file as "not paused".
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

from gateway.status import get_process_start_time, publish_runtime_status, read_runtime_status
from hermes_constants import get_process_hermes_home

logger = logging.getLogger("gateway.run")

RESTART = "restart"
UPDATE = "update"


def _reasons(runner) -> dict[str, float]:
    reasons = getattr(runner, "_dispatch_pause_reasons", None)
    if reasons is None:  # bare runners built by object.__new__ skip run_runtime_init
        reasons = runner._dispatch_pause_reasons = {}
    return reasons


def dispatch_pause_state(runner) -> tuple[set[str], Optional[float]]:
    """``(reasons, since)``: ``since`` is the epoch of the oldest live reason, None when not paused."""
    reasons = getattr(runner, "_dispatch_pause_reasons", None) or {}
    return set(reasons), (min(reasons.values()) if reasons else None)


def spawn_allowed(runner) -> bool:
    """The spawn boundary's check, asked right before each kanban spawn claims its card. It runs on
    the dispatcher's worker thread: ``bool`` of the reasons dict is one atomic read, never a mutation."""
    return not getattr(runner, "_dispatch_pause_reasons", None)


def dispatch_pause_status_fields(runner) -> dict[str, Any]:
    """The ``gateway_state.json`` fields out-of-gateway dispatchers read (:func:`gateway_restart_pause`)."""
    reasons, since = dispatch_pause_state(runner)
    return {"dispatch_paused": bool(reasons), "dispatch_pause_reasons": sorted(reasons),
            "dispatch_paused_since": since}


def publish_dispatch_pause(runner) -> None:
    try:
        publish_runtime_status(**dispatch_pause_status_fields(runner))
    except Exception:  # health: allow BLE001 -- a status write must never fail a restart request
        logger.debug("dispatch pause: status publish failed", exc_info=True)


def add_dispatch_pause(runner, reason: str) -> None:
    reasons = _reasons(runner)
    if reason not in reasons:
        reasons[reason] = time.time()
        publish_dispatch_pause(runner)


def drop_dispatch_pause(runner, *reasons: str) -> None:
    current = _reasons(runner)
    dropped = [reason for reason in reasons if current.pop(reason, None) is not None]
    if dropped:
        publish_dispatch_pause(runner)


def iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


DEFAULT_RESTART_DRAIN_CAP_MIN = 45


def restart_drain_cap_min(kanban_cfg: dict) -> int:
    """``kanban.restart_drain_cap_min`` (int >= 1); anything else is the default, warned once."""
    raw = kanban_cfg.get("restart_drain_cap_min", DEFAULT_RESTART_DRAIN_CAP_MIN)
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return raw
    logger.warning("kanban dispatcher: invalid kanban.restart_drain_cap_min=%r (needs an integer >= 1); "
                   "using default %d", raw, DEFAULT_RESTART_DRAIN_CAP_MIN)
    return DEFAULT_RESTART_DRAIN_CAP_MIN


@dataclass(frozen=True)
class GatewayRestartPause:
    """A live gateway's pending restart, as read from its ``gateway_state.json``."""

    pid: int
    since: Optional[float]

    def describe(self) -> str:
        since = iso_utc(self.since) if self.since is not None else "unknown"
        return f"gateway restart pending since {since}, pid {self.pid}"


# A ``dispatch_paused_since`` further ahead of this host's clock than this is not a timestamp it wrote.
_SINCE_FUTURE_SLACK_S = 300.0


def _int_field(value: object) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _valid_since(value: object, now: float) -> Optional[float]:
    """The record's pause start as an epoch, or None ("since unknown") when it is not a finite,
    positive number at most ``_SINCE_FUTURE_SLACK_S`` ahead of now."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    since = float(value)
    return since if math.isfinite(since) and 0 < since <= now + _SINCE_FUTURE_SLACK_S else None


def _live_pause(record: object) -> Optional[GatewayRestartPause]:
    # ``restart_requested`` is the gate: every status write restamps it, while a carried-over
    # ``dispatch_paused`` could outlive its process in a record a relaunch has not rewritten yet.
    # A pause reason is only ever set while a restart is requested, so this misses none.
    if not isinstance(record, dict) or record.get("restart_requested") is not True:
        return None
    pid, recorded_start = _int_field(record.get("pid")), _int_field(record.get("start_time"))
    if pid is None or pid <= 0 or recorded_start is None:
        return None  # no verifiable identity: a pid alone may be anyone's by now
    live_start = get_process_start_time(pid)
    if live_start is None or live_start != recorded_start:
        return None  # dead, recycled, or this host cannot say: never hold dispatch on a guess
    return GatewayRestartPause(pid=pid, since=_valid_since(record.get("dispatch_paused_since"), time.time()))


def gateway_restart_pause(kanban_root: Path) -> Optional[GatewayRestartPause]:
    """The live gateway restart pause that holds an out-of-gateway dispatch pass, or None.

    Reads this process's home and ``kanban_root`` (``kanban_db.kanban_home()``): boards are shared
    across profiles, and the gateway there holds the dispatcher lock, so its pause holds for all.
    """
    paths = dict.fromkeys(Path(home) / "gateway_state.json" for home in (get_process_hermes_home(), kanban_root))
    for path in paths:
        try:
            pause = _live_pause(read_runtime_status(path))
        except Exception:  # health: allow BLE001 -- a status probe must never break dispatch; unreadable = not paused
            logger.debug("dispatch pause: cannot read %s", path, exc_info=True)
            pause = None
        if pause is not None:
            return pause
    return None
