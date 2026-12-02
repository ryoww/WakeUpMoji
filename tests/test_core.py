from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import pytest

from wakeupmoji.core import (
    SegmentData,
    assign_process_to_job,
    close_job,
    create_kill_on_close_job,
    measure_audio_level,
    collect_media_paths,
    discover_models,
    format_timestamp,
    is_supported_media,
    language_candidates,
    model_directory_name,
    output_path_for,
    qwen_runtime_python,
    render_transcript,
)


def test_collect_media_paths_filters_and_deduplicates_supported_files(tmp_path: Path) -> None:
    """What files are accepted when a folder and duplicate file are supplied."""
    audio = tmp_path / "講義.M4A"
    video = tmp_path / "meeting.mkv"
    text = tmp_path / "notes.txt"
    typescript = tmp_path / "app.ts"
    typescript_module = tmp_path / "app.mts"
    audio.touch()
    video.touch()
    text.touch()
    typescript.touch()
    typescript_module.touch()

    assert collect_media_paths([tmp_path, audio]) == [video, audio]
    assert is_supported_media(audio)
    assert not is_supported_media(text)
    assert not is_supported_media(typescript)
    assert not is_supported_media(typescript_module)


def test_discover_models_requires_faster_whisper_files(tmp_path: Path) -> None:
    """What files identify a selectable local faster-whisper model."""
    valid = tmp_path / "Systran--faster-whisper-small"
    invalid = tmp_path / "incomplete"
    valid.mkdir()
    invalid.mkdir()
    (valid / "model.bin").touch()
    (valid / "config.json").write_text("{}", encoding="utf-8")
    (invalid / "config.json").write_text("{}", encoding="utf-8")

    models = discover_models([tmp_path])

    assert len(models) == 1
    assert models[0].name == "Systran/faster-whisper-small"
    assert models[0].path == valid.resolve()


def test_output_path_defaults_to_source_directory(tmp_path: Path) -> None:
    """What output location is chosen when no override directory is given."""
    source = tmp_path / "録音.m4a"
    source.touch()

    assert output_path_for(source, "md") == tmp_path / "録音.md"


def test_model_directory_name_is_windows_safe() -> None:
    """What directory name is produced from a Hugging Face repository ID."""
    assert model_directory_name("zh-plus/faster-whisper-large-v2-japanese-5k-steps") == (
        "zh-plus--faster-whisper-large-v2-japanese-5k-steps"
    )


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00:00.000"), (65.432, "00:01:05.432"), (3661.001, "01:01:01.001")],
)
def test_format_timestamp(seconds: float, expected: str) -> None:
    """What timestamp text is emitted for common durations."""
    assert format_timestamp(seconds) == expected


@pytest.mark.parametrize("output_format", ["md", "txt", "srt", "vtt", "json"])
def test_render_transcript_supports_every_output_format(tmp_path: Path, output_format: str) -> None:
    """What content is generated for every advertised output format."""
    segments = [SegmentData(0.0, 1.5, "おはようございます。")]

    rendered = render_transcript(tmp_path / "sample.wav", "model", "ja", 1.5, segments, output_format)

    assert "おはようございます。" in rendered
    if output_format == "json":
        assert json.loads(rendered)["segments"][0]["start"] == 0.0


def test_discover_models_detects_qwen_asr_directory(tmp_path: Path) -> None:
    """What marks a transformers-format directory as a Qwen ASR model."""
    qwen = tmp_path / "Qwen--Qwen3-ASR-1.7B-hf"
    qwen.mkdir()
    (qwen / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}), encoding="utf-8")
    (qwen / "model.safetensors").touch()

    models = discover_models([tmp_path])

    assert [(model.name, model.kind) for model in models] == [("Qwen/Qwen3-ASR-1.7B-hf", "qwen-asr")]


def test_model_bin_takes_precedence_over_qwen_config(tmp_path: Path) -> None:
    """What kind is reported when model.bin and a qwen3_asr config coexist."""
    model = tmp_path / "ambiguous"
    model.mkdir()
    (model / "model.bin").touch()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}), encoding="utf-8")

    assert [item.kind for item in discover_models([tmp_path])] == ["faster-whisper"]


def test_discover_models_skips_broken_config_and_keeps_valid_models(tmp_path: Path) -> None:
    """What happens to model discovery when one config.json is not valid JSON."""
    broken = tmp_path / "broken"
    valid = tmp_path / "Systran--faster-whisper-small"
    broken.mkdir()
    valid.mkdir()
    (broken / "config.json").write_text("{not json", encoding="utf-8")
    (valid / "model.bin").touch()
    (valid / "config.json").write_text("{}", encoding="utf-8")

    assert [model.name for model in discover_models([tmp_path])] == ["Systran/faster-whisper-small"]


def test_qwen_runtime_python_honors_environment_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What the Qwen runtime lookup returns for an existing and a missing override path."""
    interpreter = tmp_path / "python.exe"
    interpreter.touch()

    monkeypatch.setenv("WAKEUPMOJI_QWEN_PYTHON", str(interpreter))
    assert qwen_runtime_python() == interpreter

    monkeypatch.setenv("WAKEUPMOJI_QWEN_PYTHON", str(tmp_path / "missing.exe"))
    assert qwen_runtime_python() is None


def test_discover_models_skips_qwen_directory_without_weights(tmp_path: Path) -> None:
    """What happens to an interrupted download that has only config.json."""
    qwen = tmp_path / "Qwen--Qwen3-ASR-1.7B-hf"
    qwen.mkdir()
    (qwen / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}), encoding="utf-8")

    assert discover_models([tmp_path]) == []


@pytest.mark.parametrize(
    ("present_shards", "listed"),
    [
        (["a.safetensors", "b.safetensors"], True),
        (["a.safetensors"], False),
        ([], False),
    ],
)
def test_discover_models_lists_sharded_qwen_only_when_every_shard_exists(
    tmp_path: Path, present_shards: list[str], listed: bool
) -> None:
    """What decides whether a sharded Qwen directory is listed: all shards named by the index exist."""
    qwen = tmp_path / "Qwen--Qwen3-ASR-sharded"
    qwen.mkdir()
    (qwen / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}), encoding="utf-8")
    index = {"weight_map": {"layer.0": "a.safetensors", "layer.1": "b.safetensors"}}
    (qwen / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    for shard in present_shards:
        (qwen / shard).touch()

    assert bool(discover_models([tmp_path])) is listed


def test_measure_audio_level_reports_peak_rms_and_duration_of_long_recording(tmp_path: Path) -> None:
    """What peak, rms and duration are measured for a 3 minute recording with one late spike."""
    import numpy as np

    rate = 16000
    seconds = 180
    frames = rate * seconds
    base, spike = 100, 20000
    samples = np.full(frames, base, dtype="<i2")
    samples[frames - 1000] = spike
    wav_path = tmp_path / "long.wav"
    with wave.open(str(wav_path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())

    level = measure_audio_level(wav_path)

    expected_rms = (((frames - 1) * base**2 + spike**2) / frames) ** 0.5 / 32768.0
    assert level.peak == pytest.approx(spike / 32768.0)
    assert level.rms == pytest.approx(expected_rms)
    assert level.duration == pytest.approx(seconds)


@pytest.mark.skipif(os.name != "nt", reason="Job objects exist only on Windows")
def test_closing_kill_on_close_job_terminates_its_process() -> None:
    """What happens to a process assigned to a kill-on-close job when the job is closed."""
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        job = create_kill_on_close_job()
        assert job is not None
        assign_process_to_job(job, process)

        close_job(job)

        deadline = time.monotonic() + 5
        while process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


windows_only = pytest.mark.skipif(os.name != "nt", reason="requires Windows pipes")


def _call_with_timeout(func):
    result: list = []
    thread = threading.Thread(target=lambda: result.append(func()), daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "call blocked"
    return result[0]


@windows_only
def test_pipe_reader_is_unavailable_for_regular_files(tmp_path: Path) -> None:
    """What happens when stdin is a file rather than a pipe."""
    from wakeupmoji.core import pipe_reader

    with open(tmp_path / "in.txt", "wb") as handle:
        assert pipe_reader(handle.fileno()) is None


@windows_only
def test_pipe_reader_returns_only_what_has_arrived_without_blocking() -> None:
    """What a pipe reader returns before data, after data, and after the writer closes."""
    from wakeupmoji.core import pipe_reader

    read_fd, write_fd = os.pipe()
    try:
        reader = _call_with_timeout(lambda: pipe_reader(read_fd))
        assert reader is not None
        assert _call_with_timeout(reader) == b""
        os.write(write_fd, b"abc\n")
        assert _call_with_timeout(reader) == b"abc\n"
        os.close(write_fd)
        write_fd = -1
        assert _call_with_timeout(reader) is None
    finally:
        if write_fd != -1:
            os.close(write_fd)
        os.close(read_fd)


@pytest.mark.parametrize(
    ("language", "expected"),
    [("ja+en", ("ja", "en")), ("ja", None), (None, None)],
)
def test_language_candidates_returns_candidates_only_for_combined_language(
    language: str | None, expected: tuple[str, ...] | None
) -> None:
    """What candidates are offered for a combined language, and none for a single or automatic one."""
    assert language_candidates(language) == expected


@pytest.mark.parametrize("language", ["ja+", "ja+ja", "ja+EN", "ja+e"])
def test_language_candidates_rejects_malformed_combination(language: str) -> None:
    """What is refused: a missing code, a duplicated code, or a code that is not a language code."""
    with pytest.raises(ValueError):
        language_candidates(language)


@pytest.mark.skipif(os.name != "nt", reason="requires Windows environment variables")
def test_has_nvidia_gpu_ignores_missing_program_files_variables() -> None:
    """What GPU detection returns when a client passes a minimal environment."""
    python_dir = Path(__file__).resolve().parents[1] / "python"
    full_env = {**os.environ, "PYTHONPATH": str(python_dir)}
    minimal_env = {
        key: value
        for key, value in full_env.items()
        if key.upper() not in {"PROGRAMFILES", "PROGRAMW6432", "PROGRAMFILES(X86)"}
    }

    def detect(env: dict[str, str]) -> str:
        result = subprocess.run(
            [sys.executable, "-c", "from wakeupmoji.core import has_nvidia_gpu; print(has_nvidia_gpu())"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return result.stdout.strip()

    assert detect(minimal_env) == detect(full_env)
