from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from wakeupmoji.core import (
    SegmentData,
    configure_cuda_dll_paths,
    ffmpeg_path,
    has_nvidia_gpu,
    output_path_for,
    render_transcript,
)


LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int, str], None]


@dataclass(frozen=True)
class TranscriptionOptions:
    model_path: Path
    language: str | None = "ja"
    output_format: str = "md"
    output_dir: Path | None = None
    device: str = "auto"
    enhance_speech: bool = False
    overwrite: bool = False


class Transcriber:
    def __init__(self, options: TranscriptionOptions, log: LogCallback, progress: ProgressCallback) -> None:
        self.options = options
        self.log = log
        self.progress = progress

    def run(self, sources: Sequence[Path]) -> list[Path]:
        configure_cuda_dll_paths()
        model, runtime = self._load_model()
        self.log(f"モデルを読み込みました（{runtime}）")
        outputs: list[Path] = []
        total = len(sources)
        for index, source in enumerate(sources):
            self.log(f"[{index + 1}/{total}] {source.name} を処理しています")
            output = self._transcribe_one(model, source)
            outputs.append(output)
            self.progress(round((index + 1) / total * 100), source.name)
        return outputs

    def _load_model(self):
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

    def _transcribe_one(self, model, source: Path) -> Path:
        output = output_path_for(source, self.options.output_format, self.options.output_dir)
        if output.exists() and not self.options.overwrite:
            raise FileExistsError(f"出力ファイルが既にあります: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="wakeupmoji-") as temp_dir:
            wav_path = Path(temp_dir) / "audio.wav"
            self._decode_audio(source, wav_path)
            raw_segments, info = model.transcribe(
                str(wav_path),
                language=self.options.language,
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
                compression_ratio_threshold=2.4,
                no_speech_threshold=0.6,
            )
            segments = [
                SegmentData(float(segment.start), float(segment.end), segment.text.strip())
                for segment in raw_segments
                if segment.text.strip()
            ]
            language = self.options.language or str(info.language or "auto")
            content = render_transcript(
                source,
                self.options.model_path.name,
                language,
                float(info.duration or 0.0),
                segments,
                self.options.output_format,
            )
            output.write_text(content, encoding="utf-8")
        self.log(f"保存しました: {output}")
        return output

    def _decode_audio(self, source: Path, wav_path: Path) -> None:
        command = [
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-vn", "-ac", "1", "-ar", "16000",
        ]
        if self.options.enhance_speech:
            command.extend(["-af", "highpass=f=100,lowpass=f=6500,afftdn=nr=18:nf=-40,dynaudnorm=f=250:g=15"])
        command.extend(["-c:a", "pcm_s16le", str(wav_path)])
        result = subprocess.run(
            command,
            capture_output=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or "不明なFFmpegエラー"
            raise RuntimeError(f"音声の変換に失敗しました: {detail}")
