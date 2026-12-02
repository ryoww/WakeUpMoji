from __future__ import annotations

import asyncio
import sys
import textwrap
import time
from pathlib import Path
from typing import Callable

import pytest

from wakeupmoji import mcp_server
from wakeupmoji.core import LocalModel
from wakeupmoji.mcp_server import (
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_QUEUED,
    STATUS_RUNNING,
    JobManager,
    build_request,
    read_transcript_text,
)

FAKE_CLI = textwrap.dedent(
    """
    import json, sys, time
    from pathlib import Path

    def emit(event_type, **payload):
        print(json.dumps({"type": event_type, **payload}), flush=True)

    mode = sys.argv[1]
    request = json.loads(sys.stdin.readline())
    if mode == "ok":
        emit("log", message="starting")
        emit("progress", value=50, fileName="a.wav")
        outputs = []
        for source in request["inputs"]:
            out = Path(request["outputDir"]) / (Path(source).stem + ".md")
            out.write_text("transcript of " + Path(source).name, encoding="utf-8")
            outputs.append(str(out))
        emit("transcription-complete", outputs=outputs, silent=[])
        sys.exit(0)
    if mode == "fail":
        emit("error", message="boom from cli")
        sys.exit(1)
    if mode == "hang":
        emit("log", message="running")
        sys.stdin.readline()
        sys.exit(130)
    if mode == "ignore-cancel":
        emit("log", message="running")
        while True:
            time.sleep(0.1)
    """
)


@pytest.fixture
def fake_cli(tmp_path: Path) -> Callable[[str], list[str]]:
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE_CLI, encoding="utf-8")
    return lambda mode: [sys.executable, str(script), mode]


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    path = tmp_path / "a.wav"
    path.touch()
    return path


def wait_until(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("condition was not met in time")


def request_for(audio: Path, out_dir: Path) -> dict:
    return {"inputs": [str(audio)], "outputDir": str(out_dir)}


def test_successful_job_completes_with_outputs_and_progress(
    fake_cli, audio: Path, tmp_path: Path
) -> None:
    """What status, progress and outputs a finished job reports."""
    manager = JobManager(command=fake_cli("ok"))
    try:
        job = manager.start(request_for(audio, tmp_path))
        wait_until(lambda: manager.get(job.id).status == STATUS_COMPLETED)

        finished = manager.get(job.id)
        assert finished.progress == 100
        assert finished.outputs == [str(tmp_path / "a.md")]
        assert (tmp_path / "a.md").read_text(encoding="utf-8") == "transcript of a.wav"
        assert job.id in [item.id for item in manager.list()]
    finally:
        manager.shutdown()


def test_failed_job_reports_cli_error_message(fake_cli, audio: Path, tmp_path: Path) -> None:
    """What error text is exposed when the CLI emits an error and exits non-zero."""
    manager = JobManager(command=fake_cli("fail"))
    try:
        job = manager.start(request_for(audio, tmp_path))
        wait_until(lambda: manager.get(job.id).status == STATUS_FAILED)

        assert "boom from cli" in manager.get(job.id).error
    finally:
        manager.shutdown()


def test_cancel_running_job_ends_process_as_cancelled(
    fake_cli, audio: Path, tmp_path: Path
) -> None:
    """What state a running job reaches when cancelled through the cancel line."""
    manager = JobManager(command=fake_cli("hang"), stop_timeout=5.0)
    try:
        job = manager.start(request_for(audio, tmp_path))
        wait_until(lambda: manager.get(job.id).status == STATUS_RUNNING)

        started = time.monotonic()
        result = manager.cancel(job.id)

        assert result.status == STATUS_CANCELLED
        assert time.monotonic() - started < 5.0
    finally:
        manager.shutdown()


def test_cancel_kills_process_that_ignores_cancel_after_timeout(
    fake_cli, audio: Path, tmp_path: Path
) -> None:
    """What happens to a process that never honours the cancel line."""
    manager = JobManager(command=fake_cli("ignore-cancel"), stop_timeout=1.0)
    try:
        job = manager.start(request_for(audio, tmp_path))
        wait_until(lambda: manager.get(job.id).status == STATUS_RUNNING)

        result = manager.cancel(job.id, timeout=1.0)

        assert result.status == STATUS_CANCELLED
    finally:
        manager.shutdown()


def test_second_job_stays_queued_until_first_finishes(
    fake_cli, audio: Path, tmp_path: Path
) -> None:
    """What order jobs run in: one at a time, first in first out."""
    manager = JobManager(command=fake_cli("hang"), stop_timeout=5.0)
    try:
        first = manager.start(request_for(audio, tmp_path))
        second = manager.start(request_for(audio, tmp_path))
        wait_until(lambda: manager.get(first.id).status == STATUS_RUNNING)

        time.sleep(0.3)
        assert manager.get(second.id).status == STATUS_QUEUED

        manager.cancel(first.id)
        wait_until(lambda: manager.get(second.id).status == STATUS_RUNNING)
    finally:
        manager.shutdown()


def test_cancel_queued_job_never_runs(fake_cli, audio: Path, tmp_path: Path) -> None:
    """What a queued job becomes when cancelled before it starts."""
    manager = JobManager(command=fake_cli("hang"), stop_timeout=5.0)
    try:
        first = manager.start(request_for(audio, tmp_path))
        second = manager.start(request_for(audio, tmp_path))
        wait_until(lambda: manager.get(first.id).status == STATUS_RUNNING)

        assert manager.cancel(second.id).status == STATUS_CANCELLED
        manager.cancel(first.id)
        time.sleep(0.3)

        assert manager.get(second.id).status == STATUS_CANCELLED
    finally:
        manager.shutdown()


@pytest.fixture
def fake_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[LocalModel]:
    models = []
    for name in ("small", "large"):
        path = tmp_path / "models" / name
        path.mkdir(parents=True)
        models.append(LocalModel(name=name, path=path))
    monkeypatch.setattr("wakeupmoji.mcp_server.discover_models", lambda: models)
    return models


def test_build_request_expands_folder_and_resolves_options(
    tmp_path: Path, fake_models: list[LocalModel]
) -> None:
    """What CLI request is built from a folder, a model name and language auto."""
    folder = tmp_path / "rec"
    folder.mkdir()
    (folder / "one.wav").touch()
    (folder / "two.mp3").touch()
    (folder / "note.txt").touch()

    request = build_request([str(folder)], model="large", language="auto")

    assert sorted(Path(p).name for p in request["inputs"]) == ["one.wav", "two.mp3"]
    assert all(Path(p).is_absolute() for p in request["inputs"])
    assert request["language"] is None
    assert Path(request["modelPath"]) == fake_models[1].path
    assert request["outputFormat"] == "md"


def test_build_request_defaults_to_first_discovered_model(
    audio: Path, fake_models: list[LocalModel]
) -> None:
    """What model and language are used when none are specified."""
    request = build_request([str(audio)])

    assert Path(request["modelPath"]) == fake_models[0].path
    assert request["language"] == "ja"


def test_build_request_unknown_model_lists_available_names(
    audio: Path, fake_models: list[LocalModel]
) -> None:
    """What the error says when a model name is not found."""
    with pytest.raises(ValueError) as error:
        build_request([str(audio)], model="missing")

    assert "small" in str(error.value)
    assert "large" in str(error.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"output_format": "docx"},
        {"device": "tpu"},
        {"language": "ja+ja"},
        {"output_dir": "does-not-exist"},
    ],
)
def test_build_request_rejects_invalid_options(
    audio: Path, fake_models: list[LocalModel], kwargs: dict
) -> None:
    """What option values are refused."""
    with pytest.raises(ValueError):
        build_request([str(audio)], **kwargs)


def test_build_request_rejects_bad_paths(
    tmp_path: Path, fake_models: list[LocalModel]
) -> None:
    """What path inputs are refused: empty, missing, or folder without media."""
    empty_folder = tmp_path / "empty"
    empty_folder.mkdir()
    (empty_folder / "readme.txt").touch()

    for paths in ([], [str(tmp_path / "nope.wav")], [str(empty_folder)]):
        with pytest.raises(ValueError):
            build_request(paths)


def test_read_transcript_text_pages_by_characters(
    fake_cli, audio: Path, tmp_path: Path
) -> None:
    """What page and cursor are returned when reading a transcript in chunks."""
    manager = JobManager(command=fake_cli("ok"))
    try:
        job = manager.start(request_for(audio, tmp_path))
        wait_until(lambda: manager.get(job.id).status == STATUS_COMPLETED)
        output = manager.get(job.id).outputs[0]
        Path(output).write_text("あいうえおかきくけこ", encoding="utf-8")

        first = read_transcript_text(manager, output, offset=0, max_chars=4)
        last = read_transcript_text(manager, output, offset=8, max_chars=4)

        assert first["text"] == "あいうえ"
        assert first["next_offset"] == 4
        assert first["total_chars"] == 10
        assert last["text"] == "けこ"
        assert last["next_offset"] is None
    finally:
        manager.shutdown()


def test_read_transcript_text_rejects_files_outside_job_outputs(
    fake_cli, tmp_path: Path
) -> None:
    """What files can be read: only those produced by this manager's jobs."""
    secret = tmp_path / "secret.txt"
    secret.write_text("secret", encoding="utf-8")
    manager = JobManager(command=fake_cli("ok"))
    try:
        with pytest.raises(ValueError):
            read_transcript_text(manager, str(secret))
    finally:
        manager.shutdown()


def test_mcp_server_registers_expected_tools() -> None:
    """What tool names an MCP client can discover."""
    server = next(
        (
            getattr(mcp_server, name)
            for name in ("mcp", "server", "app")
            if hasattr(getattr(mcp_server, name, None), "list_tools")
        ),
        None,
    )
    if server is None:
        pytest.skip("mcp_server exposes no module-level MCPServer instance")

    tools = asyncio.run(server.list_tools())

    assert {t.name for t in tools} >= {
        "list_models",
        "start_transcription",
        "get_job",
        "cancel_job",
        "read_transcript",
    }


def test_tool_errors_reach_client_with_reason(tmp_path: Path) -> None:
    """What message a client receives when a tool rejects its input."""
    from mcp.server.mcpserver.exceptions import ToolError

    other = tmp_path / "other.txt"
    other.write_text("x", encoding="utf-8")

    with pytest.raises(ToolError, match="このサーバーが出力したファイルだけを読めます"):
        asyncio.run(mcp_server.server.call_tool("read_transcript", {"path": str(other)}))

    missing = tmp_path / "missing.wav"
    with pytest.raises(ToolError, match="ファイルが見つかりません"):
        asyncio.run(
            mcp_server.server.call_tool("start_transcription", {"paths": [str(missing)]})
        )
