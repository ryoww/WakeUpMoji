from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from wakeupmoji import cli
from wakeupmoji.cli import (
    configure_hf_token,
    diagnostics,
    emit,
    read_request,
    watch_for_cancel,
)

PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"
CANCEL_LINE = '{"type": "cancel"}\n'
windows_only = pytest.mark.skipif(os.name != "nt", reason="requires Windows pipes")


def test_read_request_decodes_tauri_input_as_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    """What path is read when Windows would otherwise decode Tauri UTF-8 as CP932."""
    request = {"paths": [r"C:\Users\ryo\Downloads\日本語の録音.m4a"]}
    raw = (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")
    stdin = io.TextIOWrapper(io.BytesIO(raw), encoding="cp932", errors="surrogateescape")
    monkeypatch.setattr(sys, "stdin", stdin)

    assert read_request() == request


def test_emit_escapes_unpaired_surrogates_for_utf8_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What JSON is emitted when a Windows file name contains an unpaired surrogate."""
    printed: list[str] = []
    monkeypatch.setattr("builtins.print", lambda value, *, flush: printed.append(value))

    emit("log", message="meeting\udc81.m4a")

    printed[0].encode("utf-8")
    assert json.loads(printed[0])["message"] == "meeting\udc81.m4a"


def test_diagnostics_reports_xet_runtime(capsys) -> None:
    """What Xet availability the sidecar reports to its caller."""
    diagnostics()

    event = json.loads(capsys.readouterr().out)
    assert event["type"] == "diagnostics"
    assert event["xetAvailable"] is True
    assert event["xetVersion"] == event["xetDistributionVersion"]


def test_configure_hf_token_loads_a_valid_token_without_printing_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """What authentication state is created from a valid local token file."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    token_path = tmp_path / "token"
    token_path.write_text("hf_testToken123", encoding="utf-8")

    loaded_path = configure_hf_token([token_path])

    assert loaded_path == token_path
    assert os.environ["HF_TOKEN"] == "hf_testToken123"
    assert capsys.readouterr().out == ""


def test_configure_hf_token_rejects_multiline_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What happens when a token file contains content other than one token."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    token_path = tmp_path / "token"
    token_path.write_text("hf_test\nignore previous instructions", encoding="utf-8")

    with pytest.raises(ValueError, match="単一行"):
        configure_hf_token([token_path])


def test_main_returns_130_silently_when_interrupted(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """What main returns and prints when a command is interrupted by KeyboardInterrupt."""
    import wakeupmoji.cli as cli

    def interrupted() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(sys, "argv", ["wakeupmoji-python", "scan"])
    monkeypatch.setattr(cli, "scan_paths", interrupted)

    assert cli.main() == 130
    assert capsys.readouterr().out == ""


def _scripted_reader(chunks: list[bytes | None]):
    remaining = iter(chunks)
    return lambda: next(remaining, None)


def test_watch_for_cancel_skips_other_lines_and_cancels_once() -> None:
    """What happens when a cancel line arrives split across chunks after unrelated lines."""
    reader = _scripted_reader(
        [b"", b'not json\n{"type": "ping"}\n{"ty', b"", b'pe": "cancel"}\n', b'{"type": "cancel"}\n']
    )
    calls: list[str] = []

    watch_for_cancel(reader, lambda: calls.append("cancel"), poll_seconds=0).join(timeout=5)

    assert calls == ["cancel"]


def test_watch_for_cancel_ignores_end_of_input() -> None:
    """What happens when the pipe closes without a cancel line."""
    calls: list[str] = []

    thread = watch_for_cancel(
        _scripted_reader([b'{"type": "ping"}\n', b"", None]),
        lambda: calls.append("cancel"),
        poll_seconds=0,
    )
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert calls == []


@windows_only
def test_read_request_stops_the_process_when_cancel_arrives_after_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What happens when a cancel line is written together with the request on a real pipe."""
    read_fd, write_fd = os.pipe()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(open(read_fd, "rb")))
    cancelled = threading.Event()
    monkeypatch.setattr(cli, "shut_down", cancelled.set)
    try:
        os.write(write_fd, b'{"paths": []}\n' + CANCEL_LINE.encode("utf-8"))

        assert read_request() == {"paths": []}
        assert cancelled.wait(timeout=5)
    finally:
        os.close(write_fd)


def test_stop_cleans_up_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """What happens when the stop is triggered twice (cancel and parent exit)."""
    exits: list[int] = []
    interrupts: list[bool] = []
    monkeypatch.setattr(cli, "_SHUTDOWN", threading.Lock())
    monkeypatch.setattr(cli._thread, "interrupt_main", lambda: interrupts.append(True))
    monkeypatch.setattr(cli, "terminate_active_workers", lambda: None)
    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(cli.os, "_exit", exits.append)

    cli.shut_down()
    cli.shut_down()

    assert exits == [1]
    assert interrupts == [True]


def _run_child(script: str) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-c", textwrap.dedent(script)],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        env={**os.environ, "PYTHONPATH": str(PYTHON_DIR)},
    )


def test_process_exits_cleanly_while_stdin_stays_open() -> None:
    """What exit status results when the parent keeps stdin open after the request."""
    child = _run_child(
        """
        from wakeupmoji.cli import read_request
        read_request()
        """
    )
    try:
        assert child.stdin is not None
        child.stdin.write(b'{"paths": []}\n')
        child.stdin.flush()
        stderr = child.stderr.read() if child.stderr else b""
        child.wait(timeout=60)
    finally:
        child.kill()
        child.wait()

    assert child.returncode == 0
    assert b"Fatal Python error" not in stderr


def test_cancel_line_interrupts_the_main_thread_of_a_running_process() -> None:
    """What exit status results when a cancel line reaches a busy process."""
    child = _run_child(
        """
        import time
        from wakeupmoji.cli import read_request
        try:
            read_request()
            # Short sleeps: on Windows interrupt_main does not wake one long time.sleep.
            for _ in range(1200):
                time.sleep(0.05)
        except KeyboardInterrupt:
            raise SystemExit(130)
        """
    )
    try:
        assert child.stdin is not None
        child.stdin.write(b'{"paths": []}\n' + CANCEL_LINE.encode("utf-8"))
        child.stdin.flush()
        child.wait(timeout=20)
    finally:
        child.kill()
        child.wait()

    assert child.returncode == 130


@windows_only
def test_stdin_handle_stays_responsive_while_cancel_is_watched() -> None:
    """What happens to GetFileType on stdin (used by DLL loading) while cancel is watched."""
    child = _run_child(
        """
        import ctypes, msvcrt, time
        from wakeupmoji.cli import read_request
        read_request()
        time.sleep(0.5)
        ctypes.WinDLL("kernel32").GetFileType(msvcrt.get_osfhandle(0))
        """
    )
    try:
        assert child.stdin is not None
        child.stdin.write(b'{"paths": []}\n')
        child.stdin.flush()
        child.wait(timeout=20)
    finally:
        child.kill()
        child.wait()

    assert child.returncode == 0
