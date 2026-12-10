"""Make a refused ``MEDIA:`` attachment loud instead of silent.

``filter_media_delivery_paths(..., dropped=list)`` reports each rejected directive as
``{"path", "reason"}``. Without this, a strict-mode refusal only logged a warning: the user got the
text alone and the model believed the file went out. Two outputs:

- :func:`user_notice` — one localized line for the user, file basenames only (never a directory:
  the refused path may itself reveal host layout).
- :func:`record_for_model` / :func:`pop_model_note` — a one-shot, API-only note the turn runner
  prepends to the session's NEXT user message (like ``_pending_model_notes``), so the model knows
  the attachment did not land. The operator hint is resolved at record time, inside the routed
  profile's media delivery scope, because that scope is gone by the next turn.

Neither output is an existence oracle: "missing" is reported only for a path under one of the
active profile's allowed delivery roots (``in_allowed_root``, judged by the validator inside the
routed media scope); any other refusal is the one generic "denied". The default advice to the model
never suggests moving a refused file somewhere deliverable: that is how strict mode would be
bypassed.
"""

from __future__ import annotations

import logging
import ntpath
import posixpath
import re
import threading
from collections import OrderedDict
from typing import Iterable, Optional

from agent.i18n import t
from gateway.media_policy import media_refused_hint

# Reason strings written by ``platforms/base.py::_validated_delivery_path``.
_REASON_KEYS = {
    "denied by the delivery policy": "denied",
    "not found on this host": "missing",
}
_MODEL_REASONS = {"denied": "refused by the delivery policy", "missing": "file not found"}
_DENIED_HINT = ("The gateway's media delivery policy refused it. Tell the user plainly that the file was "
                "not sent; do NOT copy or move a refused file somewhere else to get around the policy.")
_MISSING_HINT = ("Save the generated file under an allowed media folder (this profile's cache, or a dir "
                 "in gateway.media_delivery_allow_dirs) and send the MEDIA: line again.")
_MAX_NAMES = 3
_MAX_NAME_CHARS = 80
_MAX_SESSIONS = 512
# C0/C1 controls, zero-width (U+200B-200F, U+FEFF), line/paragraph separators, bidi overrides and
# isolates (U+202A-202E, U+2066-2069): a name must not spoof or reorder the gateway-styled line.
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2066-\u2069\ufeff]+")

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_pending: OrderedDict[str, list[tuple[str, str]]] = OrderedDict()
_hints: dict[str, str] = {}


def _display_name(raw: str) -> str:
    """Basename of ``raw`` (POSIX or Windows separators), control chars removed, length capped."""
    text = str(raw).strip().strip("\"'`").rstrip("/\\")
    name = ntpath.basename(posixpath.basename(text))
    name = _CONTROL_RE.sub(" ", name).strip() or "file"
    return name if len(name) <= _MAX_NAME_CHARS else name[:_MAX_NAME_CHARS - 1] + "…"


def _refusals(dropped: Optional[Iterable[dict]]) -> list[tuple[str, str]]:
    """``(name, reason_key)`` per reported drop, deduped by name, first reason wins. "missing" only
    for a path under an allowed root; elsewhere it would tell the user what exists on the host."""
    seen: dict[str, str] = {}
    for item in dropped or ():
        reason = _REASON_KEYS.get(str(item.get("reason", "")))
        if reason == "missing" and item.get("in_allowed_root") is not True:
            reason = "denied"
        if reason is not None:
            seen.setdefault(_display_name(item.get("path", "")), reason)
    return list(seen.items())


def _grouped(refusals: list[tuple[str, str]], reason_text) -> str:
    """``a.png, b.png (reason); c.pdf (reason)`` over the first ``_MAX_NAMES`` names, then the rest."""
    shown, hidden = refusals[:_MAX_NAMES], len(refusals) - _MAX_NAMES
    groups: dict[str, list[str]] = {}
    for name, reason in shown:
        groups.setdefault(reason, []).append(name)
    text = "; ".join(f"{', '.join(names)} ({reason_text(reason)})" for reason, names in groups.items())
    return f"{text} {reason_text('more', hidden)}" if hidden > 0 else text


def user_notice(dropped: Optional[Iterable[dict]]) -> str:
    """One line telling the user which attachments did not go out, or ``""`` when none."""
    refusals = _refusals(dropped)
    if not refusals:
        return ""

    def reason_text(key: str, count: int = 0) -> str:
        return t(f"gateway.media_refused.{'more' if key == 'more' else 'reason_' + key}", count=count)

    return t("gateway.media_refused.notice", files=_grouped(refusals, reason_text))


def _quoted(name: str) -> str:
    """``name`` in backticks with any backtick or ``]`` swapped out, so it cannot close the quote or
    the ``[Note: ...]`` bracket and speak at user-turn authority."""
    return "`" + name.replace("`", "'").replace("]", ")") + "`"


def _model_note(refusals: list[tuple[str, str]], hint: str) -> str:
    quoted = [(_quoted(name), reason) for name, reason in refusals]
    listed = _grouped(quoted, lambda key, count=0: f"and {count} more" if key == "more" else _MODEL_REASONS[key])
    default = _MISSING_HINT if all(reason == "missing" for _, reason in refusals) else _DENIED_HINT
    return (f"[Note: your previous reply's MEDIA: attachment(s) were NOT delivered; the user saw only "
            f"your text. Refused: {listed}. {hint or default}]")


def refused_hint() -> str:
    """The ACTIVE profile's ``gateway.media_refused_hint`` (``""`` = use the default advice).
    Resolve it inside the routed profile's media delivery scope."""
    return media_refused_hint()


def record_for_model(session_key: str, dropped: Optional[Iterable[dict]], hint: Optional[str] = None) -> None:
    """Queue a note for the session's next turn. ``hint`` (the operator override, ``""`` for none)
    defaults to :func:`refused_hint` resolved now, so call inside the routed profile's media
    delivery scope or pass one resolved there. Two refusals before the next turn merge into one
    note; the store keeps the newest ``_MAX_SESSIONS`` sessions."""
    refusals = _refusals(dropped)
    if not session_key or not refusals:
        return
    hint = refused_hint() if hint is None else hint
    with _lock:
        merged = dict(_pending.pop(session_key, []))
        for name, reason in refusals:
            merged.setdefault(name, reason)
        _pending[session_key] = list(merged.items())
        _hints[session_key] = hint
        while len(_pending) > _MAX_SESSIONS:
            oldest, _ = _pending.popitem(last=False)
            _hints.pop(oldest, None)


def pop_model_note(session_key: str) -> Optional[str]:
    """The pending note for ``session_key`` (consumed), else None."""
    if not session_key:
        return None
    with _lock:
        refusals = _pending.pop(session_key, None)
        hint = _hints.pop(session_key, "")
    return _model_note(refusals, hint) if refusals else None


def note_refusals(text: str, dropped: Optional[Iterable[dict]], session_key: str) -> str:
    """``text`` with the user notice on its own last line (the notice alone when ``text`` is
    empty), and the model note recorded for ``session_key``. ``text`` unchanged when nothing was
    refused."""
    notice = user_notice(dropped)
    if not notice:
        return text
    record_for_model(session_key, dropped)
    return join_notice(text, notice)


def join_notice(text: str, notice: str) -> str:
    """``notice`` on its own line after ``text``; whichever is non-empty when the other is not."""
    return f"{text}\n\n{notice}" if text and notice else text or notice


async def notify_refused_after_stream(runner, adapter, source, dropped: list[dict], hint: str,
                                      session_key: str, metadata: Optional[dict]) -> None:
    """Post-stream lane: the text is already out, so the notice is one short extra message. Runs
    after the attachments and never raises, so a failure here cannot cost a delivered file. The
    note goes under ``session_key`` (else the source's key) with ``hint`` resolved by the caller
    inside the routed profile's media scope."""
    try:
        notice = user_notice(dropped)
        if not notice:
            return
        record_for_model(session_key or runner._session_key_for_source(source), dropped, hint)
        # Not the turn-final: a stream-is-the-message adapter must not seal its stream with it.
        await adapter.send(source.chat_id, notice, metadata={**(metadata or {}), "_interim_send": True})
    except Exception:
        logger.warning("[%s] Refused-media notice failed", getattr(adapter, "name", "?"), exc_info=True)
