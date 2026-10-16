from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from wakeupmoji.transcriber import Transcriber, TranscriptionOptions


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
