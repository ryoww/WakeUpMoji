from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import wave
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from wakeupmoji.core import (
    MODEL_KIND_FASTER_WHISPER,
    MODEL_KIND_QWEN_ASR,
    QWEN_RUNTIME_ENV,
    AudioLevel,
    SegmentData,
    assign_process_to_job,
    close_job,
    configure_cuda_dll_paths,
    create_kill_on_close_job,
    detect_model_kind,
    ffmpeg_path,
    has_nvidia_gpu,
    language_candidates,
    measure_audio_level,
    output_path_for,
    qwen_runtime_python,
    render_transcript,
)


LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int, str], None]

MAX_SPAN_SECONDS = 28.0
LANGUAGE_AMBIGUITY_MARGIN = 0.6
LOGPROB_SWITCH_MARGIN = 0.1

_ACTIVE_SESSIONS: weakref.WeakSet = weakref.WeakSet()
_ACTIVE_PROCESSES: set[subprocess.Popen] = set()
_ACTIVE_PROCESSES_LOCK = threading.Lock()


@dataclass(frozen=True)
class TranscriptionOptions:
    model_path: Path
    language: str | None = "ja"
    output_format: str = "md"
    output_dir: Path | None = None
    device: str = "auto"
    enhance_speech: bool = False
    overwrite: bool = False


def run_stoppable(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    # Why not subprocess.run: on Windows its wait swallows interrupt_main, so the stop
    # handler has to kill the child to release the wait.
    process = subprocess.Popen(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    with _ACTIVE_PROCESSES_LOCK:
        _ACTIVE_PROCESSES.add(process)
    try:
        stdout, stderr = process.communicate()
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        with _ACTIVE_PROCESSES_LOCK:
            _ACTIVE_PROCESSES.discard(process)
    return subprocess.CompletedProcess(list(command), process.returncode, stdout, stderr)


def terminate_active_workers() -> None:
    for session in list(_ACTIVE_SESSIONS):
        try:
            session.terminate()
        except Exception:
            pass
    with _ACTIVE_PROCESSES_LOCK:
        processes = list(_ACTIVE_PROCESSES)
    for process in processes:
        try:
            process.kill()
        except Exception:
            pass


def qwen_worker_script() -> Path:
    # How: PyInstaller unpacks bundled data under _MEIPASS; the source tree is the fallback.
    base = getattr(sys, "_MEIPASS", None)
    if base:
        bundled = Path(base) / "qwen_worker.py"
        if bundled.is_file():
            return bundled
    return Path(__file__).with_name("qwen_worker.py")


class QwenAsrSession:
    """Drives the Qwen worker that runs inside the optional torch runtime."""

    def __init__(self, process: subprocess.Popen, runtime: str = "", diagnostics=None, job=None) -> None:
        self.process = process
        self.job = job
        self._lock = threading.Lock()
        _ACTIVE_SESSIONS.add(self)
        self.runtime = runtime
        self.detected_languages: list[str] = []
        # Why not: an undrained stderr pipe would deadlock the worker once it filled up.
        self.diagnostics = process.stderr if diagnostics is None else diagnostics

    def read_event(self) -> dict:
        while True:
            line = self.process.stdout.readline() if self.process.stdout else ""
            if not line:
                raise RuntimeError(self._failure_detail())
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue

    def _failure_detail(self) -> str:
        detail = ""
        if self.diagnostics is not None:
            try:
                self.diagnostics.seek(0)
            except Exception:
                pass
            detail = self.diagnostics.read().strip()[-2000:]
        return detail or "Qwenワーカーが応答せずに終了しました。"

    def transcribe_spans(
        self, wav_path: Path, spans: Sequence[tuple[float, float]], log: LogCallback
    ) -> list[str]:
        request = {"wavPath": str(wav_path), "segments": [[start, end] for start, end in spans]}
        self.process.stdin.write(f"{json.dumps(request, ensure_ascii=True)}\n")
        self.process.stdin.flush()
        while True:
            event = self.read_event()
            kind = event.get("type")
            if kind == "log":
                log(str(event.get("message", "")))
            elif kind == "texts":
                self.detected_languages = [str(name) for name in event.get("languages", [])]
                texts = [str(text) for text in event.get("texts", [])]
                if len(texts) != len(spans):
                    raise RuntimeError(
                        f"Qwenワーカーの応答件数が発話区間の数と一致しません（区間 {len(spans)} 件、応答 {len(texts)} 件）。"
                    )
                return texts
            elif kind == "error":
                raise RuntimeError(str(event.get("message", "Qwenワーカーでエラーが発生しました。")))

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                if self.process.stdin is not None:
                    self.process.stdin.close()
                self.process.wait(timeout=30)
        except Exception:
            self.terminate()
        finally:
            self._release_job()
            self._discard_diagnostics()
            _ACTIVE_SESSIONS.discard(self)

    def _release_job(self) -> None:
        with self._lock:
            job, self.job = self.job, None
        close_job(job)

    def terminate(self) -> None:
        # How: closing the kill-on-close job takes the worker's whole process tree with it.
        if self.job is not None:
            try:
                self._release_job()
            except Exception:
                pass
        else:
            try:
                self.process.kill()
            except Exception:
                pass
        try:
            self.process.wait(timeout=5)
        except Exception:
            pass

    def _discard_diagnostics(self) -> None:
        log = getattr(self.diagnostics, "name", None)
        try:
            self.diagnostics.close()
        except Exception:
            pass
        if isinstance(log, str):
            try:
                Path(log).unlink(missing_ok=True)
            except OSError:
                # Why not: a child still holding the handle makes this fail on Windows; that must not fail a finished run.
                pass


class Transcriber:
    def __init__(self, options: TranscriptionOptions, log: LogCallback, progress: ProgressCallback) -> None:
        self.options = options
        self.log = log
        self.progress = progress
        self.silent_sources: list[str] = []
        self.model_kind = MODEL_KIND_FASTER_WHISPER

    def run(self, sources: Sequence[Path]) -> list[Path]:
        language_candidates(self.options.language)
        configure_cuda_dll_paths()
        model, runtime = self._load_model()
        self.log(f"モデルを読み込みました（{runtime}）")
        outputs: list[Path] = []
        total = len(sources)
        try:
            for index, source in enumerate(sources):
                self.log(f"[{index + 1}/{total}] {source.name} を処理しています")
                output = self._transcribe_one(model, source)
                outputs.append(output)
                self.progress(round((index + 1) / total * 100), source.name)
        except BaseException:
            if isinstance(model, QwenAsrSession):
                model.terminate()
            raise
        finally:
            if isinstance(model, QwenAsrSession):
                model.close()
        return outputs

    def _load_model(self):
        if detect_model_kind(self.options.model_path) == MODEL_KIND_QWEN_ASR:
            self.model_kind = MODEL_KIND_QWEN_ASR
            return self._load_qwen_session()
        return self._load_faster_whisper()

    def _load_faster_whisper(self):
        from faster_whisper import WhisperModel

        requested = self.options.device
        use_cuda = requested == "cuda" or (requested == "auto" and has_nvidia_gpu())
        if use_cuda:
            try:
                return WhisperModel(str(self.options.model_path), device="cuda", compute_type="float16"), "CUDA / float16"
            except Exception as exc:
                if requested == "cuda":
                    raise
                self.log(f"GPUを利用できないためCPUへ切り替えます: {exc}")
        return WhisperModel(str(self.options.model_path), device="cpu", compute_type="int8"), "CPU / int8"

    def _load_qwen_session(self):
        interpreter = qwen_runtime_python()
        if interpreter is None:
            configured = os.environ.get(QWEN_RUNTIME_ENV)
            if configured:
                raise RuntimeError(
                    f"環境変数 {QWEN_RUNTIME_ENV} に指定された {configured} が見つかりません。パスを確認してください。"
                )
            raise RuntimeError(
                "Qwenモデルの実行にはtorchを入れた別のPythonランタイムが必要です。"
                "モデル保存先の隣に runtime\\.venv を用意するか、環境変数 WAKEUPMOJI_QWEN_PYTHON で"
                "python.exe のパスを指定してください。scripts\\setup-qwen-runtime.ps1 で作成できます。"
            )
        script = qwen_worker_script()
        if not script.is_file():
            raise RuntimeError(f"Qwenワーカーが見つかりません: {script}")
        diagnostics = tempfile.NamedTemporaryFile(
            prefix="wakeupmoji-qwen-", suffix=".log", mode="w+",
            encoding="utf-8", errors="backslashreplace", delete=False,
        )
        # Why not: -I keeps the runtime from picking up modules next to the worker script.
        try:
            process = subprocess.Popen(
                [str(interpreter), "-I", str(script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=diagnostics,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                text=True,
                encoding="utf-8",
                errors="backslashreplace",
                bufsize=1,
            )
        except BaseException:
            diagnostics.close()
            try:
                Path(diagnostics.name).unlink(missing_ok=True)
            except OSError:
                pass
            raise
        job = create_kill_on_close_job()
        if job is not None:
            try:
                assign_process_to_job(job, process)
            except OSError as exc:
                close_job(job)
                job = None
                self.log(f"警告: Qwenワーカーをジョブに登録できませんでした。キャンセル時に停止が遅れる場合があります: {exc}")
        session = QwenAsrSession(process, diagnostics=diagnostics, job=job)
        init = {
            "modelPath": str(self.options.model_path),
            "device": self.options.device,
            "language": None if language_candidates(self.options.language) else self.options.language,
        }
        if language_candidates(self.options.language):
            self.log("Qwen3-ASR では「日本語＋英語」を指定できないため、言語を自動判定して文字起こしします。")
        try:
            process.stdin.write(f"{json.dumps(init, ensure_ascii=True)}\n")
            process.stdin.flush()
            while True:
                event = session.read_event()
                kind = event.get("type")
                if kind == "log":
                    self.log(str(event.get("message", "")))
                elif kind == "ready":
                    session.runtime = str(event.get("runtime", "Qwen"))
                    return session, session.runtime
                elif kind == "error":
                    raise RuntimeError(str(event.get("message", "Qwenワーカーの起動に失敗しました。")))
        except BaseException:
            session.terminate()
            session.close()
            raise

    def _transcribe_one(self, model, source: Path) -> Path:
        output = output_path_for(source, self.options.output_format, self.options.output_dir)
        if output.exists() and not self.options.overwrite:
            raise FileExistsError(f"出力ファイルが既にあります: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="wakeupmoji-") as temp_dir:
            wav_path = Path(temp_dir) / "audio.wav"
            level = self._decode_audio(source, wav_path)
            if level is not None and level.is_silent:
                self.log(f"警告: {source.name} の音声トラックは無音です。文字起こしをスキップしました。")
                self.silent_sources.append(source.name)
                segments: list[SegmentData] = []
                duration = level.duration
                language = self.options.language or "unknown"
            elif self.model_kind == MODEL_KIND_QWEN_ASR:
                segments, duration, language = self._transcribe_qwen(model, source, wav_path)
            else:
                segments, duration, language = self._transcribe_faster_whisper(model, source, wav_path)
            content = render_transcript(
                source,
                self.options.model_path.name,
                language,
                duration,
                segments,
                self.options.output_format,
            )
            output.write_text(content, encoding="utf-8", errors="backslashreplace")
        self.log(f"保存しました: {output}")
        return output

    def _transcribe_faster_whisper(self, model, source: Path, wav_path: Path):
        candidates = language_candidates(self.options.language)
        if candidates:
            return self._transcribe_by_span(model, source, wav_path, candidates)
        raw_segments, info = model.transcribe(
            str(wav_path),
            language=self.options.language,
            beam_size=5,
            vad_filter=True,
            multilingual=True,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.6,
        )
        segments = [
            SegmentData(float(segment.start), float(segment.end), segment.text.strip())
            for segment in raw_segments
            if segment.text.strip()
        ]
        if not segments:
            self._warn_no_speech(source)
        return segments, float(info.duration or 0.0), self.options.language or str(info.language or "auto")

    def _transcribe_by_span(self, model, source: Path, wav_path: Path, candidates: tuple[str, ...]):
        spans, duration = self._speech_spans(wav_path)
        if not spans:
            self._warn_no_speech(source)
            return [], duration, self.options.language
        self.log(f"{len(spans)} 個の発話区間を検出しました")
        audio, rate = self._read_wav(wav_path)
        segments: list[SegmentData] = []
        counts = {code: 0 for code in candidates}
        switched = 0
        total = len(spans)
        for done, (start, end) in enumerate(spans, start=1):
            chunk = audio[int(start * rate):int(end * rate)]
            probabilities = dict(model.detect_language(audio=chunk)[2])
            ranked = sorted(candidates, key=lambda code: probabilities.get(code, 0.0), reverse=True)
            language = ranked[0]
            # How: only spans where the language probabilities are close are transcribed in both
            # languages; the runner-up wins only when its confidence is clearly higher.
            # Why not probability alone or confidence alone: accented English is often detected
            # as Japanese, while a Japanese rendering of English speech can score a higher avg_logprob.
            gap = probabilities.get(ranked[0], 0.0) - probabilities.get(ranked[1], 0.0) if len(ranked) > 1 else 1.0
            raw_segments, confidence = self._transcribe_span(model, chunk, language)
            if gap < LANGUAGE_AMBIGUITY_MARGIN:
                runner_up = ranked[1]
                runner_segments, runner_confidence = self._transcribe_span(model, chunk, runner_up)
                if runner_confidence - confidence > LOGPROB_SWITCH_MARGIN:
                    language, raw_segments = runner_up, runner_segments
                    switched += 1
            counts[language] += 1
            segments.extend(
                SegmentData(float(segment.start) + start, float(segment.end) + start, segment.text.strip())
                for segment in raw_segments
                if segment.text.strip()
            )
            if done % 10 == 0 or done == total:
                self.log(f"{done}/{total} 区間を文字起こししました")
        breakdown = "、".join(f"{code} {counts[code]} 区間" for code in candidates)
        self.log(f"言語の内訳: {breakdown}（確信度で切り替え {switched} 区間）")
        if not segments:
            self._warn_no_speech(source)
        used = [code for code in candidates if counts[code]]
        return segments, duration, "+".join(used) or self.options.language

    def _transcribe_span(self, model, chunk, language: str) -> tuple[list, float]:
        # Why not multilingual=True: it cannot be limited to the candidates and may pick zh/ko etc.
        generator, _ = model.transcribe(
            chunk,
            language=language,
            multilingual=False,
            vad_filter=False,
            beam_size=5,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.6,
        )
        raw_segments = list(generator)
        tokens = sum(len(segment.tokens) for segment in raw_segments)
        if not tokens:
            return raw_segments, float("-inf")
        weighted = sum(segment.avg_logprob * len(segment.tokens) for segment in raw_segments)
        return raw_segments, weighted / tokens

    def _transcribe_qwen(self, session: QwenAsrSession, source: Path, wav_path: Path):
        spans, duration = self._speech_spans(wav_path)
        if not spans:
            self._warn_no_speech(source)
            return [], duration, self.options.language or "auto"
        self.log(f"{len(spans)} 個の発話区間を検出しました")
        texts = session.transcribe_spans(wav_path, spans, self.log)
        segments = [
            SegmentData(start, end, text.strip())
            for (start, end), text in zip(spans, texts)
            if text.strip()
        ]
        if not segments:
            self._warn_no_speech(source)
        detected = next((name for name in getattr(session, "detected_languages", []) if name), "")
        if language_candidates(self.options.language):
            return segments, duration, detected or "auto"
        return segments, duration, self.options.language or detected or "auto"

    def _read_wav(self, wav_path: Path):
        import numpy as np

        with wave.open(str(wav_path), "rb") as wav:
            rate = wav.getframerate()
            audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        return audio, rate

    def _speech_spans(self, wav_path: Path) -> tuple[list[tuple[float, float]], float]:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        audio, rate = self._read_wav(wav_path)
        if audio.size == 0:
            return [], 0.0
        # How: capping span length keeps one span inside Whisper's 30 s window and inside
        # the Qwen worker's max_new_tokens budget.
        timestamps = get_speech_timestamps(
            audio,
            VadOptions(max_speech_duration_s=MAX_SPAN_SECONDS),
            sampling_rate=rate,
        )
        return [(chunk["start"] / rate, chunk["end"] / rate) for chunk in timestamps], audio.size / rate

    def _warn_no_speech(self, source: Path) -> None:
        self.log(
            f"警告: {source.name} から音声区間を検出できませんでした。"
            "音量が極端に小さいか、話し声が含まれていない可能性があります。"
        )
        self.silent_sources.append(source.name)

    def _decode_audio(self, source: Path, wav_path: Path) -> AudioLevel | None:
        command = [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-vn", "-ac", "1", "-ar", "16000",
        ]
        if self.options.enhance_speech:
            command.extend(["-af", "highpass=f=100,lowpass=f=6500,afftdn=nr=18:nf=-40,dynaudnorm=f=250:g=15"])
        command.extend(["-c:a", "pcm_s16le", str(wav_path)])
        result = run_stoppable(command)
        if result.returncode != 0:
            detail = result.stderr.strip() or "不明なFFmpegエラー"
            raise RuntimeError(f"音声の変換に失敗しました: {detail}")
        try:
            return measure_audio_level(wav_path)
        except Exception:
            return None
