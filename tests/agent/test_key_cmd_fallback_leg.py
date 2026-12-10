"""A ``key_cmd`` that refuses to mint fails over at once, and a long chain still answers.

Incident 2026-12-10: a fallback leg whose ``key_cmd`` is a quota gate (exits 3 while held) was
activated anyway; the SDK wrapped the refusal as ``APIConnectionError``, so the stream and turn
retry loops asked the gate six more times. Every fallback activation also spent one rebuilt
restart, so the turn ended (``rebuilt_restart_limit_exceeded``, no answer) right after the last,
working leg was activated.
"""

from __future__ import annotations

import logging
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest

from agent.chat_completion_helpers import _StreamingCall
from agent.command_token_source import CommandTokenError, CommandTokenSource
from run_agent import AIAgent


def _agent(fb_chain):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
    ):
        agent = AIAgent(
            api_key="primary-key-abcdef12", base_url="https://open.bigmodel.cn/api/coding/paas/v4",
            provider="zai", model="glm-5.4", quiet_mode=True, skip_context_files=True,
            skip_memory=True, fallback_model=fb_chain,
        )
    agent.client = MagicMock()
    return agent


class _RateLimitError(Exception):
    status_code = 429

    def __init__(self):
        super().__init__("Error code: 429 - rate limit exceeded")
        self.response = SimpleNamespace(headers={})
        self.body = {"error": {"message": "rate limit exceeded"}}


def _answer(content):
    msg = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], model="m", usage=None)


def _wrapped_refusal() -> openai.APIConnectionError:
    """What the openai SDK raises when the api_key callable raises: a connection error from it."""
    try:
        raise CommandTokenError("key_cmd for provider 'gate' exited 3.")
    except CommandTokenError as refusal:
        err = openai.APIConnectionError(request=httpx.Request("POST", "http://gate.test/v1/chat/completions"))
        err.__cause__ = refusal
        return err


def _mock_client(base_url, api_key="fb-key"):
    client = MagicMock()
    client.base_url, client.api_key = base_url, api_key
    client._custom_headers = client.default_headers = None
    return client


def _run(agent, clients, behaviour):
    """Drive one real turn. ``behaviour(provider)`` returns an answer or raises; a callable
    api_key is minted per request, as the SDK does."""
    calls = []

    def fake_api_call(api_kwargs):
        calls.append(agent.provider)
        if callable(agent.api_key):
            try:
                agent.api_key()
            except CommandTokenError as refusal:
                raise openai.APIConnectionError(request=httpx.Request("POST", "http://x.test")) from refusal
        return behaviour(agent.provider)

    with (
        patch.object(agent, "_interruptible_api_call", side_effect=fake_api_call),
        patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        patch("agent.agent_runtime_helpers.time.sleep"),
        patch("agent.auxiliary_client.resolve_provider_client",
              side_effect=lambda provider, model=None, **_kw: (clients[provider], model)),
        patch("hermes_cli.model_normalize.normalize_model_for_provider", side_effect=lambda m, p: m),
        patch("agent.model_metadata.get_model_context_length", return_value=200000),
    ):
        result = agent.run_conversation("hello")
    return result, calls


def test_key_cmd_leg_that_refuses_is_skipped_without_a_request(caplog, monkeypatch):
    helper_runs = []

    real_run = subprocess.run

    def gate_exits_3(command, *args, **kw):  # the gate's answer while held; its stdout never surfaces
        if command != "gate-helper":
            return real_run(command, *args, **kw)
        helper_runs.append(command)
        return subprocess.CompletedProcess(command, 3, stdout="secret-token-never-logged", stderr="")

    monkeypatch.setattr("agent.command_token_source.subprocess.run", gate_exits_3)
    chain = [
        {"provider": "minimax", "model": "MiniMax-M4", "base_url": "https://gate.test/v1"},
        {"provider": "openrouter", "model": "anthropic/claude-sonnet-5-5", "base_url": "https://openrouter.ai/api/v1"},
    ]
    agent = _agent(chain)
    gated = MagicMock()
    gated.base_url, gated._custom_headers, gated.default_headers = "https://gate.test/v1", None, None
    gated._api_key_provider = CommandTokenSource("gate-helper", "gate")
    clients = {"minimax": gated, "openrouter": _mock_client("https://openrouter.ai/api/v1")}

    def behaviour(provider):
        if provider == "zai":
            raise _RateLimitError()
        return _answer("answered on the working leg")

    with caplog.at_level(logging.WARNING):
        result, calls = _run(agent, clients, behaviour)

    assert result["final_response"] == "answered on the working leg"
    assert "minimax" not in calls  # zero request attempts on the gated leg
    assert calls[-1] == "openrouter"
    assert "key_cmd refused a token (gate exited 3)" in caplog.text
    assert "secret-token-never-logged" not in caplog.text and "gate-helper" not in caplog.text
    assert helper_runs == ["gate-helper"]  # asked once at activation, never per retry
    # The gate may open later in the session: the leg is not benched for the session.
    assert not any(key and "minimax" in str(key) for key in agent._unavailable_fallback_keys)


def test_request_time_key_cmd_refusal_is_not_retried_and_fails_over_once():
    chain = [{"provider": "openrouter", "model": "anthropic/claude-sonnet-5-5",
              "base_url": "https://openrouter.ai/api/v1"}]
    agent = _agent(chain)
    clients = {"openrouter": _mock_client("https://openrouter.ai/api/v1")}

    def behaviour(provider):
        if provider == "zai":
            raise _wrapped_refusal()
        return _answer("answered after failover")

    result, calls = _run(agent, clients, behaviour)

    assert result["final_response"] == "answered after failover"
    assert calls == ["zai", "openrouter"]


def test_stream_retry_does_not_re_ask_a_refusing_key_cmd():
    call = _StreamingCall.__new__(_StreamingCall)
    call._request_cancelled = {"value": False}
    call.result = {}
    err = _wrapped_refusal()
    assert call._handle_stream_error(err, attempt=0, max_retries=2) is False
    assert call.result["error"] is err


def test_five_leg_chain_answers_on_the_last_leg():
    providers = ["minimax", "deepseek", "nvidia", "openrouter"]
    chain = [{"provider": p, "model": f"{p}-model", "base_url": f"https://{p}.test/v1"} for p in providers]
    agent = _agent(chain)
    clients = {p: _mock_client(f"https://{p}.test/v1") for p in providers}

    def behaviour(provider):
        if provider != "openrouter":
            raise _RateLimitError()
        return _answer("answered on leg five")

    result, calls = _run(agent, clients, behaviour)

    assert result["final_response"] == "answered on leg five"
    assert result.get("turn_exit_reason") != "rebuilt_restart_limit_exceeded"
    assert calls == ["zai", *providers]


@pytest.mark.parametrize("chain_len", [0, 4])
def test_rebuilt_restart_runaway_still_ends(chain_len):
    """A fallback that re-arms the rebuilt restart forever still ends the turn, at a fixed cap."""
    from agent.turn_iteration_prep import apply_retry_restarts
    from agent.turn_retry_state import TurnRetryState

    budget = SimpleNamespace(refund=lambda: None)
    agent = SimpleNamespace(iteration_budget=budget, _fallback_chain=[{}] * chain_len)
    restart_count, actions = 0, []
    while len(actions) < 50 and (not actions or actions[-1] != "break"):
        _retry = TurnRetryState()
        _retry.restart_with_rebuilt_messages = True
        verdict = apply_retry_restarts(
            agent, _retry=_retry, response=None, interrupted=False, messages=[], conversation_history=[],
            user_message="hi", api_kwargs={}, current_turn_user_idx=0, final_response=None, retry_count=0,
            max_retries=3, api_call_count=1, restart_count=restart_count, length_continue_retries=0,
            _preflight_compression_blocked=True, _turn_exit_reason="unknown",
        )
        actions.append(verdict.action)
        restart_count = verdict.restart_count
    assert actions == ["continue"] * (3 + chain_len) + ["break"]
    assert verdict._turn_exit_reason == "rebuilt_restart_limit_exceeded"
