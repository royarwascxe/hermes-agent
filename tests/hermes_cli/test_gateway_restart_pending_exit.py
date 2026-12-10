"""``hermes gateway restart -y`` exits nonzero while the graceful restart is still pending.

The systemd path signals SIGUSR1 and waits its budget; when the gateway is still alive with live
work it leaves it running (it restarts itself once idle). That used to exit 0, so a caller read a
restart that had not happened as done. ``hermes update`` keeps its own status for the same case.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest

import hermes_cli.gateway as gateway_cli
from hermes_cli import gateway_service_owner
from hermes_cli import update_cmd_drain_report as drain_report
from hermes_cli.update_cmd_drain_report import GATEWAY_RESTART_PENDING_EXIT_CODE


@pytest.fixture
def systemd_gateway(monkeypatch):
    """An installed user unit whose live gateway (PID 654) gets SIGUSR1; nothing real is signalled."""
    calls = []
    monkeypatch.setattr(gateway_cli, "_systemd_unit_installed", lambda: True)
    monkeypatch.setattr(gateway_cli, "_reap_unsupervised_gateway_orphans", lambda *a, **k: False)
    monkeypatch.setattr(gateway_cli, "_select_systemd_scope", lambda system=False: False)
    monkeypatch.setattr(gateway_cli, "_require_service_installed", lambda action, system=False: None)
    monkeypatch.setattr(gateway_cli, "_preflight_user_systemd", lambda **kwargs: None)
    monkeypatch.setattr(gateway_service_owner, "refuse_foreign_systemd_unit", lambda action, system: None)
    monkeypatch.setattr(gateway_cli, "refresh_systemd_unit_if_needed", lambda system=False: None)
    monkeypatch.setattr(gateway_cli, "_get_restart_exit_wait_budget", lambda: 27.0)
    monkeypatch.setattr(gateway_cli, "probe_gateway_loop_liveness", lambda pid, **k: "alive")
    monkeypatch.setattr("gateway.status.get_running_pid", lambda: 654)
    monkeypatch.setattr(
        gateway_cli, "_run_systemctl",
        lambda args, **kwargs: calls.append(args) or SimpleNamespace(returncode=0, stdout="", stderr=""))
    return calls


def _restart():
    gateway_cli._cmd_restart(argparse.Namespace(system=False, all=False, force=False, interrupt=True, detach=False))


@pytest.mark.platforms("linux")
def test_a_restart_still_pending_at_the_timeout_exits_with_the_pending_code(systemd_gateway, monkeypatch, capsys):
    monkeypatch.setattr(gateway_cli, "_graceful_restart_via_sigusr1", lambda pid, timeout, **_: False)
    monkeypatch.setattr(drain_report, "restart_left_pending", lambda pid, home=None, *, start_time: True)

    with pytest.raises(SystemExit) as exc:
        _restart()

    assert exc.value.code == GATEWAY_RESTART_PENDING_EXIT_CODE != 0
    out = capsys.readouterr().out
    assert "Gateway PID 654: still running live work" in out and "left running" in out
    assert f"restart still pending after 27s; exit {GATEWAY_RESTART_PENDING_EXIT_CODE}" in out
    assert systemd_gateway == []  # left running: no systemctl restart/stop of a working gateway


@pytest.mark.platforms("linux")
def test_a_restart_that_landed_exits_zero(systemd_gateway, monkeypatch, capsys):
    monkeypatch.setattr(gateway_cli, "_graceful_restart_via_sigusr1", lambda pid, timeout, **_: True)
    monkeypatch.setattr(gateway_cli, "_wait_for_systemd_service_restart",
                        lambda system=False, previous_pid=None, replacement_observed=None: True)

    _restart()  # returns: rc 0

    assert "restart still pending" not in capsys.readouterr().out


def test_restart_yes_help_says_the_restart_is_graceful_and_names_the_exit_code(capsys):
    from hermes_cli.subcommands.gateway import build_gateway_parser

    parser = argparse.ArgumentParser()
    build_gateway_parser(parser.add_subparsers(dest="command"), cmd_gateway=lambda a: None,
                         cmd_proxy=None, cmd_gateway_enroll=None)
    with pytest.raises(SystemExit):
        parser.parse_args(["gateway", "restart", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "graceful" in help_text
    assert "pauses kanban dispatch" in help_text
    assert f"Exits {GATEWAY_RESTART_PENDING_EXIT_CODE} if the restart is still pending" in help_text
    assert "they are interrupted" not in help_text
