from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

import wakeupmoji.transcriber as transcriber_module
from wakeupmoji.core import AudioLevel
from wakeupmoji.transcriber import (
    QwenAsrSession,
    Transcriber,
    TranscriptionOptions,
    run_stoppable,
    terminate_active_workers,
)


class EmptyModel:
    def __init__(self) -> None:
        self.options = {}

    def transcribe(self, _path: str, **_options):
        self.options = _options
        return [], SimpleNamespace(language="ja", duration=1.0)


def test_transcript_output_escapes_unpaired_surrogates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What is saved when a Windows source name contains an unpaired surrogate."""
    output = tmp_path / "meeting.md"
    monkeypatch.setattr("wakeupmoji.transcriber.output_path_for", lambda *_args: output)
    monkeypatch.setattr(Transcriber, "_decode_audio", lambda *_args: None)
    worker = Transcriber(
        TranscriptionOptions(model_path=tmp_path / "model"),
        lambda _message: None,
        lambda _value, _file_name: None,
    )

    result = worker._transcribe_one(EmptyModel(), Path("meeting\udc81.m4a"))

    assert result == output
    assert "meeting\\udc81.m4a" in output.read_text(encoding="utf-8")


def test_transcriber_detects_language_for_each_audio_segment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What faster-whisper option is used for alternating Japanese and English audio."""
    output = tmp_path / "lesson.json"
    monkeypatch.setattr("wakeupmoji.transcriber.output_path_for", lambda *_args: output)
    monkeypatch.setattr(Transcriber, "_decode_audio", lambda *_args: None)
    model = EmptyModel()
    worker = Transcriber(
        TranscriptionOptions(model_path=tmp_path / "model", output_format="json", language=None),
        lambda _message: None,
        lambda _value, _file_name: None,
    )

    worker._transcribe_one(model, Path("lesson.mp3"))

    assert model.options["language"] is None
    assert model.options["multilingual"] is True


def _silent_logger() -> Transcriber:
    return Transcriber(
        TranscriptionOptions(model_path=Path("model")),
        lambda _message: None,
        lambda _value, _file_name: None,
    )


class FakeQwenSession:
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def transcribe_spans(self, _wav_path, _spans, _log) -> list[str]:
        return self.texts


class FakeStream:
    def __init__(self, lines: list[str]) -> None:
        self.lines = list(lines)

    def readline(self) -> str:
        return self.lines.pop(0) if self.lines else ""

    def read(self) -> str:
        return "".join(self.lines)


def test_speech_spans_converts_vad_samples_to_seconds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What seconds the VAD sample offsets become, and what duration is reported."""
    wav_path = tmp_path / "audio.wav"
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 48000)
    monkeypatch.setattr(
        "faster_whisper.vad.get_speech_timestamps",
        lambda *_args, **_kwargs: [{"start": 16000, "end": 32000}],
    )

    spans, duration = _silent_logger()._speech_spans(wav_path)

    assert spans == [(1.0, 2.0)]
    assert duration == 3.0


def test_transcribe_qwen_pairs_each_span_with_its_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """What segments are produced when each speech span is paired with its text."""
    worker = _silent_logger()
    monkeypatch.setattr(Transcriber, "_speech_spans", lambda *_args: ([(0.0, 1.5), (3.0, 4.2)], 5.0))

    segments, duration, _language = worker._transcribe_qwen(
        FakeQwenSession(["最初の発話", "次の発話"]), Path("a.mp3"), Path("a.wav")
    )

    assert [(s.start, s.end, s.text) for s in segments] == [
        (0.0, 1.5, "最初の発話"),
        (3.0, 4.2, "次の発話"),
    ]
    assert duration == 5.0


def test_transcribe_qwen_drops_blank_text_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    """What happens to a span whose transcription is only whitespace."""
    worker = _silent_logger()
    monkeypatch.setattr(Transcriber, "_speech_spans", lambda *_args: ([(0.0, 1.0), (2.0, 3.0)], 4.0))

    segments, _duration, _language = worker._transcribe_qwen(
        FakeQwenSession(["本文", "   "]), Path("a.mp3"), Path("a.wav")
    )

    assert [s.text for s in segments] == ["本文"]
    assert worker.silent_sources == []


def test_transcribe_qwen_warns_when_every_span_is_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    """What is recorded when every speech span comes back empty."""
    worker = _silent_logger()
    monkeypatch.setattr(Transcriber, "_speech_spans", lambda *_args: ([(0.0, 1.0), (2.0, 3.0)], 4.0))

    segments, _duration, _language = worker._transcribe_qwen(
        FakeQwenSession(["", " "]), Path("quiet.mp3"), Path("a.wav")
    )

    assert segments == []
    assert worker.silent_sources == ["quiet.mp3"]


def test_load_qwen_session_explains_how_to_prepare_missing_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What error is raised when no Qwen runtime is available."""
    monkeypatch.setattr("wakeupmoji.transcriber.qwen_runtime_python", lambda *_args: None)

    with pytest.raises(RuntimeError, match="WAKEUPMOJI_QWEN_PYTHON"):
        _silent_logger()._load_qwen_session()


def test_qwen_session_read_event_skips_blank_and_broken_lines() -> None:
    """What event is returned when blank and malformed lines come first."""
    process = SimpleNamespace(stdout=FakeStream(["\n", "not json\n", '{"type": "ready"}\n']), stderr=None)

    assert QwenAsrSession(process).read_event() == {"type": "ready"}


def test_qwen_session_read_event_reports_stderr_when_worker_exits() -> None:
    """What detail the error carries when the worker exits without replying."""
    process = SimpleNamespace(stdout=FakeStream([]), stderr=FakeStream(["torch import failed\n"]))

    with pytest.raises(RuntimeError, match="torch import failed"):
        QwenAsrSession(process).read_event()


class NoopQwenSession(FakeQwenSession):
    def close(self) -> None:
        pass

    def terminate(self) -> None:
        pass


class SpeechModel:
    def transcribe(self, _path: str, **_options):
        segment = SimpleNamespace(start=0.0, end=1.0, text="whisper result")
        return [segment], SimpleNamespace(language="ja", duration=1.0)


def _forbidden(name: str):
    def fail(*_args, **_kwargs):
        raise AssertionError(f"{name} must not be called for this model folder")

    return fail


def _run_with_model_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: Path, *, whisper, qwen
) -> str:
    source = tmp_path / "talk.mp3"
    source.touch()
    monkeypatch.setattr(Transcriber, "_load_faster_whisper", whisper)
    monkeypatch.setattr(Transcriber, "_load_qwen_session", qwen)
    monkeypatch.setattr(
        Transcriber, "_decode_audio", lambda *_args: AudioLevel(peak=0.5, rms=0.1, duration=1.0)
    )
    monkeypatch.setattr(Transcriber, "_speech_spans", lambda *_args: ([(0.0, 1.0)], 1.0))
    worker = Transcriber(
        TranscriptionOptions(model_path=folder, output_format="md"),
        lambda _message: None,
        lambda _value, _file_name: None,
    )

    outputs = worker.run([source])

    assert outputs == [tmp_path / "talk.md"]
    return outputs[0].read_text(encoding="utf-8")


def test_run_uses_faster_whisper_for_ctranslate2_model_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What backend run uses for a folder with model.bin: faster-whisper only, never Qwen."""
    folder = tmp_path / "whisper-model"
    folder.mkdir()
    (folder / "model.bin").touch()
    (folder / "config.json").write_text("{}", encoding="utf-8")

    text = _run_with_model_folder(
        tmp_path,
        monkeypatch,
        folder,
        whisper=lambda _self: (SpeechModel(), "CPU / int8"),
        qwen=_forbidden("_load_qwen_session"),
    )

    assert "whisper result" in text


def test_run_uses_qwen_for_qwen3_asr_model_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What backend run uses for a qwen3_asr folder with weights: Qwen only, never faster-whisper."""
    folder = tmp_path / "qwen-model"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}), encoding="utf-8")
    (folder / "model.safetensors").touch()

    text = _run_with_model_folder(
        tmp_path,
        monkeypatch,
        folder,
        whisper=_forbidden("_load_faster_whisper"),
        qwen=lambda _self: (NoopQwenSession(["qwen result"]), "CPU / float32"),
    )

    assert "qwen result" in text


# --- real subprocess protocol -------------------------------------------------

WORKER_TEMPLATE = '''
import json, sys, time

MODE = {mode!r}

if MODE == "crash":
    sys.stderr.write("torch import failed\\n")
    sys.stderr.flush()
    sys.exit(1)

init = json.loads(sys.stdin.readline())

def send(**payload):
    sys.stdout.write(json.dumps(payload) + "\\n")
    sys.stdout.flush()

if MODE == "init_error":
    send(type="error", message="model could not be loaded")
    sys.exit(1)

send(type="ready", runtime="Fake / test")
for line in sys.stdin:
    request = json.loads(line)
    count = len(request["segments"])
    if MODE == "hang":
        time.sleep(60)
    elif MODE == "short":
        send(type="texts", texts=["x"] * (count - 1), languages=[])
    else:
        send(type="texts", texts=["t%d" % i for i in range(count)], languages=["Japanese"] * count)
'''


@pytest.fixture
def fake_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Factory that points the transcriber at a stdlib-only fake worker run by a real interpreter."""
    temp_dir = tmp_path / "tmp"
    temp_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_dir))
    monkeypatch.setenv("WAKEUPMOJI_QWEN_PYTHON", sys.executable)

    def install(mode: str) -> Path:
        script = tmp_path / f"worker_{mode}.py"
        script.write_text(WORKER_TEMPLATE.format(mode=mode), encoding="utf-8")
        monkeypatch.setattr(transcriber_module, "qwen_worker_script", lambda: script)
        return temp_dir

    return install


def _leftover_logs(temp_dir: Path) -> list[Path]:
    return list(temp_dir.glob("wakeupmoji-qwen-*.log"))


def test_load_qwen_session_reports_worker_stderr_and_leaves_no_log(fake_worker) -> None:
    """What error and temp files remain when the worker dies at startup writing to stderr."""
    temp_dir = fake_worker("crash")

    with pytest.raises(RuntimeError, match="torch import failed"):
        _silent_logger()._load_qwen_session()

    assert _leftover_logs(temp_dir) == []


def test_load_qwen_session_raises_worker_error_event_and_leaves_no_log(fake_worker) -> None:
    """What error and temp files remain when the worker answers init with an error event."""
    temp_dir = fake_worker("init_error")

    with pytest.raises(RuntimeError, match="model could not be loaded"):
        _silent_logger()._load_qwen_session()

    assert _leftover_logs(temp_dir) == []


def test_qwen_session_returns_one_text_per_span_and_cleans_up_on_close(fake_worker) -> None:
    """What a started session returns per request, and that close stops the worker and removes its log."""
    temp_dir = fake_worker("ok")

    session, runtime = _silent_logger()._load_qwen_session()
    try:
        texts = session.transcribe_spans(Path("ignored.wav"), [(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)], lambda _m: None)
        process = session.process
    finally:
        session.close()

    assert runtime == "Fake / test"
    assert texts == ["t0", "t1", "t2"]
    assert session.detected_languages == ["Japanese"] * 3
    assert process.poll() is not None
    assert _leftover_logs(temp_dir) == []


def test_qwen_session_rejects_response_with_fewer_texts_than_spans(fake_worker) -> None:
    """What error is raised when the worker returns fewer texts than the requested spans."""
    fake_worker("short")

    session, _runtime = _silent_logger()._load_qwen_session()
    try:
        with pytest.raises(RuntimeError, match="一致しません"):
            session.transcribe_spans(Path("ignored.wav"), [(0.0, 1.0), (2.0, 3.0)], lambda _m: None)
    finally:
        session.close()


def test_terminate_active_workers_interrupts_a_blocked_request(fake_worker) -> None:
    """What happens to a request waiting on an unresponsive worker when cancellation terminates workers."""
    fake_worker("hang")

    session, _runtime = _silent_logger()._load_qwen_session()
    timer = threading.Timer(0.5, terminate_active_workers)
    started = time.monotonic()
    try:
        timer.start()
        with pytest.raises(RuntimeError):
            session.transcribe_spans(Path("ignored.wav"), [(0.0, 1.0)], lambda _m: None)
        elapsed = time.monotonic() - started
        assert session.process.wait(timeout=5) is not None
    finally:
        timer.cancel()
        session.close()

    assert elapsed < 10


def test_load_qwen_session_names_missing_interpreter_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the error says when WAKEUPMOJI_QWEN_PYTHON points at a path that does not exist."""
    missing = tmp_path / "no-such-python.exe"
    monkeypatch.setenv("WAKEUPMOJI_QWEN_PYTHON", str(missing))

    with pytest.raises(RuntimeError) as error:
        _silent_logger()._load_qwen_session()

    assert str(missing) in str(error.value)


def test_close_ignores_failure_to_delete_the_diagnostics_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What happens to close when the temporary log cannot be deleted because it is still locked."""
    log = tmp_path / "worker.log"
    diagnostics = log.open("w+", encoding="utf-8")
    process = SimpleNamespace(poll=lambda: 0, stdout=None, stderr=None)

    def locked(*_args, **_kwargs):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", locked)

    QwenAsrSession(process, diagnostics=diagnostics).close()


PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"
SLEEP_COMMAND = [sys.executable, "-c", "import time; time.sleep(60)"]


def test_run_stoppable_returns_what_subprocess_run_would() -> None:
    """What result is returned for a finished command with output and a failing exit code."""
    script = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"

    result = run_stoppable([sys.executable, "-c", script])

    assert result.returncode == 3
    assert result.stdout.strip() == "out"
    assert result.stderr.strip() == "err"


def test_terminate_active_workers_stops_a_running_stoppable_command() -> None:
    """What happens to a long external command when active workers are terminated."""
    results: list[subprocess.CompletedProcess[str]] = []
    thread = threading.Thread(target=lambda: results.append(run_stoppable(SLEEP_COMMAND)), daemon=True)
    thread.start()
    try:
        time.sleep(1.0)
        terminate_active_workers()
        thread.join(timeout=10)
    finally:
        terminate_active_workers()

    assert not thread.is_alive()
    assert results and results[0].returncode != 0


@pytest.mark.skipif(os.name != "nt", reason="requires Windows interrupt behaviour")
def test_cancel_during_external_conversion_cleans_up_without_waiting_for_forced_exit() -> None:
    """What happens to the temp directory when cancel arrives while an external command runs."""
    script = textwrap.dedent(
        """
        import sys, tempfile, threading, time
        from wakeupmoji import cli
        from wakeupmoji.transcriber import run_stoppable

        def cancel_later():
            time.sleep(1)
            cli.shut_down()

        threading.Thread(target=cancel_later, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory(prefix="wakeupmoji-test-") as directory:
                print(directory, flush=True)
                run_stoppable([sys.executable, "-c", "import time; time.sleep(60)"])
        except KeyboardInterrupt:
            raise SystemExit(130)
        """
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "PYTHONPATH": str(PYTHON_DIR)},
    )
    try:
        assert child.stdout is not None
        directory = Path(child.stdout.readline().decode("utf-8").strip())
        child.wait(timeout=4 + 1)
    finally:
        child.kill()
        child.wait()

    assert child.returncode == 130
    assert not directory.exists()


# --- combined language (ja+en) --------------------------------------------------


class DetectingModel:
    """faster-whisper stand-in: detect_language answers per speech span in call order."""

    def __init__(
        self,
        probabilities: list[list[tuple[str, float]]],
        confidences: list[dict[str, float]] | None = None,
    ) -> None:
        self.probabilities = list(probabilities)
        # avg_logprob per language for each span; equal values mean no language is more convincing.
        self.confidences = confidences or [{} for _ in probabilities]
        self.span_index = -1

    def detect_language(self, audio=None, **_options):
        self.span_index += 1
        ranked = self.probabilities[self.span_index]
        best = max(ranked, key=lambda item: item[1])
        return best[0], best[1], ranked

    def transcribe(self, _audio, language=None, **_options):
        segment = SimpleNamespace(
            start=0.5,
            end=1.0,
            text=f"said in {language}",
            avg_logprob=self.confidences[self.span_index].get(language, -0.5),
            tokens=[1, 2, 3],
        )
        return [segment], SimpleNamespace(language=language, duration=1.0)


def _write_silent_wav(path: Path, seconds: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000 * seconds)


def _transcribe_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: DetectingModel,
    spans: list[tuple[float, float]],
    logs: list[str] | None = None,
) -> dict:
    output = tmp_path / "talk.json"
    monkeypatch.setattr("wakeupmoji.transcriber.output_path_for", lambda *_args: output)
    monkeypatch.setattr(
        Transcriber, "_decode_audio", lambda _self, _source, wav_path: _write_silent_wav(wav_path, 6)
    )
    monkeypatch.setattr(Transcriber, "_speech_spans", lambda *_args: (spans, 6.0))
    worker = Transcriber(
        TranscriptionOptions(model_path=tmp_path / "model", output_format="json", language="ja+en"),
        (lambda _message: None) if logs is None else logs.append,
        lambda _value, _file_name: None,
    )

    worker._transcribe_one(model, Path("talk.mp3"))

    return json.loads(output.read_text(encoding="utf-8"))


def test_combined_language_transcribes_each_span_in_its_most_likely_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What language each span is transcribed in, where it lands in time, and that a non-candidate winner is ignored."""
    model = DetectingModel(
        [
            [("zh", 0.6), ("ja", 0.3), ("en", 0.1)],
            [("zh", 0.5), ("en", 0.4), ("ja", 0.1)],
        ]
    )

    data = _transcribe_json(tmp_path, monkeypatch, model, [(1.0, 2.0), (4.0, 5.0)])

    assert [(s["start"], s["end"], s["text"]) for s in data["segments"]] == [
        (1.5, 2.0, "said in ja"),
        (4.5, 5.0, "said in en"),
    ]
    assert data["language"] == "ja+en"


def test_combined_language_is_labelled_with_only_the_languages_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What language label is written when every span turned out to be English."""
    model = DetectingModel([[("en", 0.8), ("ja", 0.1)], [("en", 0.7), ("ja", 0.2)]])

    data = _transcribe_json(tmp_path, monkeypatch, model, [(1.0, 2.0), (4.0, 5.0)])

    assert data["language"] == "en"


def test_combined_language_keeps_a_clearly_detected_language_even_if_the_other_sounds_more_confident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What text is written when detection is decisive: the detected language wins over a higher en confidence."""
    model = DetectingModel([[("ja", 0.9), ("en", 0.05)]], [{"ja": -0.9, "en": -0.1}])

    data = _transcribe_json(tmp_path, monkeypatch, model, [(1.0, 2.0)])

    assert [(s["text"]) for s in data["segments"]] == ["said in ja"]
    assert data["language"] == "ja"


def test_combined_language_switches_to_the_runner_up_when_detection_is_unsure_and_it_is_clearly_more_confident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What text and label are written when detection is unsure and en is clearly more confident."""
    model = DetectingModel([[("ja", 0.5), ("en", 0.4)]], [{"ja": -0.74, "en": -0.40}])

    data = _transcribe_json(tmp_path, monkeypatch, model, [(1.0, 2.0)])

    assert [(s["text"]) for s in data["segments"]] == ["said in en"]
    assert data["language"] == "en"


def test_combined_language_keeps_the_detected_language_when_the_runner_up_is_only_slightly_more_confident(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What text is written when detection is unsure and en is only marginally more confident."""
    model = DetectingModel([[("ja", 0.5), ("en", 0.4)]], [{"ja": -0.45, "en": -0.40}])

    data = _transcribe_json(tmp_path, monkeypatch, model, [(1.0, 2.0)])

    assert [(s["text"]) for s in data["segments"]] == ["said in ja"]
    assert data["language"] == "ja"


def test_combined_language_log_reports_how_many_spans_were_switched_by_confidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the language breakdown log says when one of two spans was switched by confidence."""
    model = DetectingModel(
        [[("ja", 0.9), ("en", 0.05)], [("ja", 0.5), ("en", 0.4)]],
        [{}, {"ja": -0.74, "en": -0.40}],
    )
    logs: list[str] = []

    _transcribe_json(tmp_path, monkeypatch, model, [(1.0, 2.0), (4.0, 5.0)], logs)

    assert any("確信度で切り替え 1 区間" in line for line in logs)
    assert any("ja 1 区間、en 1 区間" in line for line in logs)


def test_run_rejects_duplicated_combined_language_before_loading_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What happens for language ja+ja: a ValueError, with no model loaded."""
    source = tmp_path / "talk.mp3"
    source.touch()
    monkeypatch.setattr(Transcriber, "_load_faster_whisper", _forbidden("_load_faster_whisper"))
    worker = Transcriber(
        TranscriptionOptions(model_path=tmp_path / "model", language="ja+ja"),
        lambda _message: None,
        lambda _value, _file_name: None,
    )

    with pytest.raises(ValueError):
        worker.run([source])


def test_qwen_receives_automatic_language_for_combined_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What language the Qwen worker is told on init when ja+en is chosen: none, so it detects by itself."""
    received = tmp_path / "init.json"
    script = tmp_path / "worker_record_init.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import json, sys
            init = json.loads(sys.stdin.readline())
            open({str(received)!r}, "w", encoding="utf-8").write(json.dumps(init))
            sys.stdout.write(json.dumps({{"type": "ready", "runtime": "Fake"}}) + "\\n")
            sys.stdout.flush()
            sys.stdin.readline()
            """
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("WAKEUPMOJI_QWEN_PYTHON", sys.executable)
    monkeypatch.setattr(transcriber_module, "qwen_worker_script", lambda: script)
    worker = Transcriber(
        TranscriptionOptions(model_path=tmp_path / "qwen", language="ja+en"),
        lambda _message: None,
        lambda _value, _file_name: None,
    )

    session, _runtime = worker._load_qwen_session()
    session.close()

    assert json.loads(received.read_text(encoding="utf-8"))["language"] is None
