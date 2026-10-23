from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import pytest

from wakeupmoji.cli import configure_hf_token, diagnostics, emit, read_request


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
