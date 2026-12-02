from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import anyio.to_thread
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from wakeupmoji.core import (
    assign_process_to_job,
    available_model_roots,
    close_job,
    collect_media_paths,
    create_kill_on_close_job,
    discover_models,
    language_candidates,
    qwen_runtime_python,
)

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"
OUTPUT_FORMATS = ("md", "txt", "srt", "vtt", "json")
DEVICES = ("auto", "cuda", "cpu")

LOG_LIMIT = 500
DEFAULT_STOP_TIMEOUT = 15.0
MAX_READ_CHARS = 100000
_FINISHED = (STATUS_COMPLETED, STATUS_FAILED, STATUS_CANCELLED)


def _normalize(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def build_request(
    paths: Sequence[str],
    model: str | None = None,
    language: str | None = "ja",
    output_format: str = "md",
    output_dir: str | None = None,
    device: str = "auto",
    enhance_speech: bool = False,
    overwrite: bool = False,
) -> dict:
    if not paths:
        raise ValueError("文字起こしするファイルを指定してください。")
    for path in paths:
        if not Path(path).exists():
            raise ValueError(f"ファイルが見つかりません: {path}")
    media = collect_media_paths([Path(path) for path in paths])
    inputs = list(dict.fromkeys(str(path.resolve()) for path in media))
    if not inputs:
        raise ValueError("対応する音声・動画ファイルが見つかりませんでした。")

    if output_format not in OUTPUT_FORMATS:
        raise ValueError(f"出力形式は {', '.join(OUTPUT_FORMATS)} のいずれかを指定してください: {output_format}")
    if device not in DEVICES:
        raise ValueError(f"デバイスは {', '.join(DEVICES)} のいずれかを指定してください: {device}")

    language_value = None if language is None or language in ("", "auto") else language
    language_candidates(language_value)

    resolved_dir: str | None = None
    if output_dir:
        out = Path(output_dir).resolve()
        if not out.is_dir():
            raise ValueError(f"出力先フォルダが見つかりません: {output_dir}")
        resolved_dir = str(out)

    return {
        "inputs": inputs,
        "modelPath": _resolve_model(model),
        "language": language_value,
        "outputFormat": output_format,
        "outputDir": resolved_dir,
        "device": device,
        "enhanceSpeech": enhance_speech,
        "overwrite": overwrite,
    }


def _resolve_model(model: str | None) -> str:
    models = discover_models()
    if model is None:
        if not models:
            raise ValueError("利用できるモデルがありません。アプリの「モデル管理」からモデルをダウンロードしてください。")
        return str(models[0].path)
    if Path(model).is_dir():
        return str(Path(model).resolve())
    for candidate in models:
        if candidate.name == model:
            return str(candidate.path)
    names = ", ".join(candidate.name for candidate in models) or "なし"
    raise ValueError(f"モデルが見つかりません: {model}（利用できるモデル: {names}）")


@dataclass
class Job:
    id: str
    request: dict
    status: str = STATUS_QUEUED
    progress: int = 0
    current_file: str | None = None
    outputs: list[str] = field(default_factory=list)
    silent: list[str] = field(default_factory=list)
    error: str | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=LOG_LIMIT))
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    # Not part of the public snapshot: the manager needs these to cancel a running job.
    cancel_requested: bool = field(default=False, repr=False)
    process: subprocess.Popen | None = field(default=None, repr=False)
    done: threading.Event = field(default_factory=threading.Event, repr=False)

    def snapshot(self, log_lines: int = 20) -> dict:
        if self.started_at is None:
            elapsed = 0.0
        else:
            elapsed = (self.finished_at or time.time()) - self.started_at
        lines = list(self.logs)
        tail = lines[-log_lines:] if log_lines > 0 else []
        return {
            "job_id": self.id,
            "status": self.status,
            "progress": self.progress,
            "current_file": self.current_file,
            "files": list(self.request.get("inputs", [])),
            "outputs": list(self.outputs),
            "silent": list(self.silent),
            "error": self.error,
            "elapsed_seconds": round(elapsed, 1),
            "log_tail": tail,
        }


class JobManager:
    def __init__(self, command: Sequence[str] | None = None, stop_timeout: float = DEFAULT_STOP_TIMEOUT) -> None:
        self._command = list(command) if command else [sys.executable, "-m", "wakeupmoji.cli", "transcribe"]
        self._stop_timeout = stop_timeout
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._pending: deque[Job] = deque()
        self._wakeup = threading.Condition(self._lock)
        self._closing = False
        self._worker = threading.Thread(target=self._work, name="wakeupmoji-jobs", daemon=True)
        self._worker.start()

    def start(self, request: dict) -> Job:
        job = Job(id=uuid.uuid4().hex[:8], request=request)
        with self._lock:
            self._jobs[job.id] = job
            self._pending.append(job)
            self._wakeup.notify()
        return job

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise ValueError(f"ジョブが見つかりません: {job_id}")
        return job

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda job: job.created_at)

    def queue_position(self, job: Job) -> int:
        """Number of jobs ahead of `job` (running plus earlier queued)."""
        with self._lock:
            ahead = sum(1 for other in self._jobs.values() if other.status == STATUS_RUNNING and other is not job)
            if job in self._pending:
                ahead += list(self._pending).index(job)
            return ahead

    def cancel(self, job_id: str, timeout: float | None = None) -> Job:
        job = self.get(job_id)
        wait = self._stop_timeout if timeout is None else timeout
        with self._lock:
            if job.status == STATUS_QUEUED:
                if job in self._pending:
                    self._pending.remove(job)
                self._finish(job, STATUS_CANCELLED)
                return job
            if job.status != STATUS_RUNNING:
                return job
            job.cancel_requested = True
            process = job.process
        if process is not None:
            self._send_cancel(process)
        if not job.done.wait(wait):
            if process is not None:
                process.kill()
            job.done.wait(5.0)
        return job

    def shutdown(self) -> None:
        with self._lock:
            self._closing = True
            while self._pending:
                self._finish(self._pending.popleft(), STATUS_CANCELLED)
            running = [job for job in self._jobs.values() if job.status == STATUS_RUNNING]
            self._wakeup.notify_all()
        for job in running:
            self.cancel(job.id)

    def _finish(self, job: Job, status: str) -> None:
        with self._lock:
            job.status = status
            job.finished_at = time.time()
            job.done.set()

    def _work(self) -> None:
        while True:
            with self._lock:
                while not self._pending and not self._closing:
                    self._wakeup.wait()
                if self._closing:
                    return
                job = self._pending.popleft()
                job.status = STATUS_RUNNING
                job.started_at = time.time()
            try:
                self._run(job)
            except Exception as exc:  # keep the worker alive for later jobs
                with self._lock:
                    job.error = job.error or f"{type(exc).__name__}: {exc}"
                    self._finish(job, STATUS_CANCELLED if job.cancel_requested else STATUS_FAILED)

    @staticmethod
    def _send_cancel(process: subprocess.Popen) -> None:
        try:
            assert process.stdin is not None
            process.stdin.write(b'{"type":"cancel"}\n')
            process.stdin.flush()
        except (OSError, ValueError, AssertionError):
            pass  # the process already exited, so there is nothing left to cancel

    def _run(self, job: Job) -> None:
        process = subprocess.Popen(
            self._command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        win_job: int | None = None
        try:
            if os.name == "nt":
                try:
                    win_job = create_kill_on_close_job()
                    if win_job is not None:
                        assign_process_to_job(win_job, process)
                except Exception as exc:
                    job.logs.append(f"[mcp] 子プロセスのジョブ登録に失敗しました: {exc}")
            with self._lock:
                job.process = process
                cancel_early = job.cancel_requested

            stderr_lines: deque[str] = deque(maxlen=20)
            stderr_thread = threading.Thread(target=self._drain_stderr, args=(process, job, stderr_lines), daemon=True)
            stderr_thread.start()

            assert process.stdin is not None and process.stdout is not None
            # Stdin stays open: closing it would make the CLI unable to receive the cancel line.
            try:
                process.stdin.write((json.dumps(job.request, ensure_ascii=False) + "\n").encode("utf-8"))
                process.stdin.flush()
            except OSError:
                pass  # exit code handling below reports the failure
            if cancel_early:
                self._send_cancel(process)

            for raw in process.stdout:
                self._apply_line(job, raw.decode("utf-8", errors="replace").strip())
            code = process.wait()
            stderr_thread.join(timeout=2.0)

            with self._lock:
                if job.cancel_requested:
                    self._finish(job, STATUS_CANCELLED)
                elif code == 0:
                    job.progress = 100
                    self._finish(job, STATUS_COMPLETED)
                else:
                    if not job.error:
                        job.error = stderr_lines[-1] if stderr_lines else f"終了コード {code} で停止しました。"
                    self._finish(job, STATUS_FAILED)
        finally:
            try:
                if process.stdin:
                    process.stdin.close()
            except OSError:
                pass
            if process.poll() is None:
                process.kill()
            close_job(win_job)

    @staticmethod
    def _drain_stderr(process: subprocess.Popen, job: Job, tail: deque[str]) -> None:
        assert process.stderr is not None
        for raw in process.stderr:
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line:
                tail.append(line)
                job.logs.append(f"[stderr] {line}")

    @staticmethod
    def _apply_line(job: Job, line: str) -> None:
        if not line:
            return
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            job.logs.append(line)
            return
        if not isinstance(event, dict):
            job.logs.append(line)
            return
        kind = event.get("type")
        if kind == "log":
            job.logs.append(str(event.get("message", "")))
        elif kind == "progress":
            job.progress = int(event.get("value", job.progress))
            job.current_file = event.get("fileName", job.current_file)
        elif kind == "transcription-complete":
            job.outputs = [str(path) for path in event.get("outputs", [])]
            job.silent = [str(path) for path in event.get("silent", [])]
        elif kind == "error":
            job.error = str(event.get("message", ""))
        else:
            job.logs.append(line)


def read_transcript_text(manager: JobManager, path: str, offset: int = 0, max_chars: int = 20000) -> dict:
    target = _normalize(path)
    allowed = {_normalize(output) for job in manager.list() for output in job.outputs}
    if target not in allowed:
        raise ValueError(f"このサーバーが出力したファイルだけを読めます: {path}")
    text = Path(target).read_text(encoding="utf-8")
    offset = max(0, offset)
    max_chars = min(max(1, max_chars), MAX_READ_CHARS)
    end = offset + max_chars
    return {
        "path": str(path),
        "text": text[offset:end],
        "offset": offset,
        "next_offset": end if end < len(text) else None,
        "total_chars": len(text),
    }


INSTRUCTIONS = """\
WakeUpMoji の文字起こしを依頼・監視・キャンセルします。
1. start_transcription で開始します。すぐに job_id が返り、処理は裏で進みます。
2. 30〜60 秒おきに get_job で進捗を確認します。2 時間の録音で 6〜12 分かかります。
3. status が completed になったら、outputs のパスを read_transcript で読みます。
ジョブは 1 件ずつ順に処理され、後から依頼したものは待ち行列に入ります。
output_dir を省略すると、出力は元ファイルと同じフォルダに保存されます。
"""

server = MCPServer("wakeupmoji", instructions=INSTRUCTIONS)
MANAGER = JobManager()
atexit.register(MANAGER.shutdown)


@contextmanager
def _tool_errors() -> Iterator[None]:
    # Why not let ValueError through: the SDK replaces every exception except ToolError
    # with a generic message, so the reason would never reach the client.
    try:
        yield
    except (ValueError, OSError) as exc:
        raise ToolError(str(exc)) from exc


def _snapshot_with_queue(job: Job) -> dict:
    snapshot = job.snapshot()
    snapshot["queue_position"] = MANAGER.queue_position(job)
    return snapshot


@server.tool(
    description="利用できる文字起こしモデルと、モデルの検索先、Qwen 用ランタイムの場所を返します。",
    annotations=ToolAnnotations(read_only_hint=True),
)
async def list_models() -> dict[str, Any]:
    def collect() -> dict[str, Any]:
        runtime = qwen_runtime_python()
        return {
            "models": [
                {"name": model.name, "path": str(model.path), "kind": model.kind}
                for model in discover_models()
            ],
            "roots": [str(root) for root in available_model_roots()],
            "qwen_runtime": str(runtime) if runtime else None,
        }

    with _tool_errors():
        return await anyio.to_thread.run_sync(collect)


@server.tool(
    description=(
        "音声・動画ファイル（またはそれを含むフォルダ）の文字起こしを開始します。処理の完了は待たず、すぐ job_id を返します。"
        "進捗は get_job で確認してください。"
        "language は ja（既定）、en など言語コード、ja+en（日本語と英語が混ざる録音向け）、auto（自動判定）を指定できます。"
        "output_format は md / txt / srt / vtt / json、device は auto / cuda / cpu です。"
        "model を省略すると見つかった先頭のモデルを使い、output_dir を省略すると元ファイルと同じフォルダに出力します。"
    ),
)
async def start_transcription(
    paths: list[str],
    model: str | None = None,
    language: str | None = "ja",
    output_format: str = "md",
    output_dir: str | None = None,
    device: str = "auto",
    enhance_speech: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    def start() -> dict[str, Any]:
        request = build_request(
            paths, model, language, output_format, output_dir, device, enhance_speech, overwrite
        )
        return _snapshot_with_queue(MANAGER.start(request))

    with _tool_errors():
        return await anyio.to_thread.run_sync(start)


@server.tool(
    description=(
        "ジョブの進捗を返します。job_id を省略すると全ジョブの一覧（job_id / status / progress / files）を返します。"
        "log_lines は末尾から返すログの行数です。"
    ),
    annotations=ToolAnnotations(read_only_hint=True),
)
async def get_job(job_id: str | None = None, log_lines: int = 20) -> dict[str, Any]:
    with _tool_errors():
        if job_id:
            return MANAGER.get(job_id).snapshot(log_lines)
        return {
            "jobs": [
                {"job_id": job.id, "status": job.status, "progress": job.progress, "files": list(job.request["inputs"])}
                for job in MANAGER.list()
            ]
        }


@server.tool(
    description="ジョブをキャンセルします。待機中なら取り消し、実行中なら停止を待ってから最終状態を返します。",
    annotations=ToolAnnotations(destructive_hint=True, idempotent_hint=True),
)
async def cancel_job(job_id: str) -> dict[str, Any]:
    with _tool_errors():
        job = await anyio.to_thread.run_sync(MANAGER.cancel, job_id)
    return job.snapshot()


@server.tool(
    description=(
        "このサーバーが出力した文字起こしファイルを読みます。長い場合は next_offset を offset に渡して続きを読みます。"
    ),
    annotations=ToolAnnotations(read_only_hint=True),
)
async def read_transcript(path: str, offset: int = 0, max_chars: int = 20000) -> dict[str, Any]:
    with _tool_errors():
        return await anyio.to_thread.run_sync(read_transcript_text, MANAGER, path, offset, max_chars)


def main() -> None:
    # Why not stdout: it is the MCP transport. Only stderr is re-encoded, because the SDK
    # logs there in the console code page (cp932) and the text arrives garbled.
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    server.run("stdio")


if __name__ == "__main__":
    main()
