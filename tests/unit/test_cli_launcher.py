from __future__ import annotations

from nvd_claude_proxy.cli.main import _resolve_claude_code_max_output_tokens


def test_claude_code_max_output_defaults_above_model_cap(monkeypatch):
    monkeypatch.delenv("NCP_CLAUDE_CODE_MAX_OUTPUT_TOKENS", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", raising=False)

    assert _resolve_claude_code_max_output_tokens(16_384) == "65536"


def test_claude_code_max_output_preserves_larger_parent_value(monkeypatch):
    monkeypatch.delenv("NCP_CLAUDE_CODE_MAX_OUTPUT_TOKENS", raising=False)
    monkeypatch.setenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "131072")

    assert _resolve_claude_code_max_output_tokens(16_384) == "131072"


def test_claude_code_max_output_ncp_override_wins(monkeypatch):
    monkeypatch.setenv("NCP_CLAUDE_CODE_MAX_OUTPUT_TOKENS", "98304")
    monkeypatch.setenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "131072")

    assert _resolve_claude_code_max_output_tokens(16_384) == "98304"


def test_claude_code_max_output_never_below_model_cap(monkeypatch):
    monkeypatch.setenv("NCP_CLAUDE_CODE_MAX_OUTPUT_TOKENS", "1000")
    monkeypatch.delenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", raising=False)

    assert _resolve_claude_code_max_output_tokens(16_384) == "16384"


def test_bind_preflight_check_free_port(monkeypatch):
    import socket

    from nvd_claude_proxy.cli.main import bind_preflight_check

    # Mock socket to succeed on bind
    class DummySocket:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def bind(self, address):
            pass  # port is free

    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: DummySocket())
    # Should complete without raising sys.exit or error
    bind_preflight_check("127.0.0.1", 8788)


def test_bind_preflight_check_port_in_use_raises_exit(monkeypatch, capsys):
    import socket
    import subprocess
    import sys

    import pytest

    from nvd_claude_proxy.cli.main import bind_preflight_check

    # Mock socket to fail on bind
    class DummySocket:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def bind(self, address):
            raise OSError("address in use")

    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: DummySocket())
    monkeypatch.delenv("PROXY_AUTO_KILL", raising=False)
    monkeypatch.setattr(sys, "argv", ["/usr/local/bin/nim"])

    # Mock subprocess.run for lsof lookup
    class DummyCompletedProcess:
        stdout = "95669\n"

    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: DummyCompletedProcess()
    )

    with pytest.raises(SystemExit) as excinfo:
        bind_preflight_check("127.0.0.1", 8787)

    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "[bind-preflight] port 8787 is already in use (PID 95669)." in captured.out
    assert "Set PROXY_AUTO_KILL=1 to free it automatically, or run:" in captured.out
    assert "nim kill --port 8787" in captured.out


def test_bind_preflight_check_port_in_use_with_auto_kill(monkeypatch):
    import os
    import socket
    import subprocess
    import sys

    from nvd_claude_proxy.cli.main import bind_preflight_check

    bind_calls = []

    # Mock socket to fail first, then succeed after auto-kill
    class DummySocket:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def bind(self, address):
            bind_calls.append(address)
            if len(bind_calls) == 1:
                raise OSError("address in use")
            # second time it succeeds because it was killed!

    monkeypatch.setattr(socket, "socket", lambda *args, **kwargs: DummySocket())
    monkeypatch.setenv("PROXY_AUTO_KILL", "1")
    monkeypatch.setattr(sys, "argv", ["ncp"])

    # Mock subprocess.run for lsof lookup
    class DummyCompletedProcess:
        stdout = "95669\n"

    monkeypatch.setattr(
        subprocess, "run", lambda *args, **kwargs: DummyCompletedProcess()
    )

    killed_pids = []
    def dummy_kill(pid, sig):
        killed_pids.append((pid, sig))
        # Raise ProcessLookupError when probing if dead
        if sig == 0:
            raise ProcessLookupError()

    monkeypatch.setattr(os, "kill", dummy_kill)

    # Should run successfully without exiting
    bind_preflight_check("127.0.0.1", 8788)

    # Verify we attempted to TERM PID 95669
    assert (95669, 15) in killed_pids  # 15 is signal.SIGTERM
    # We checked bind twice (first fails, gets killed, second succeeds)
    assert len(bind_calls) == 2
