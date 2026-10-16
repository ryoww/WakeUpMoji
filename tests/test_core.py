from __future__ import annotations

import json
from pathlib import Path

import pytest

from wakeupmoji.core import (
    SegmentData,
    collect_media_paths,
    discover_models,
    format_timestamp,
    is_supported_media,
    model_directory_name,
    output_path_for,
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
