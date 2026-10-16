from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sysconfig
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


MEDIA_EXTENSIONS = frozenset(
    {
        ".3g2", ".3gp", ".aac", ".ac3", ".aiff", ".alac", ".amr", ".ape",
        ".avi", ".caf", ".dts", ".eac3", ".f4a", ".f4v", ".flac", ".flv",
        ".m2ts", ".m4a", ".m4b", ".m4v", ".mka", ".mkv", ".mov", ".mp2",
        ".mp3", ".mp4", ".mpeg", ".mpg", ".oga", ".ogg", ".ogv",
        ".opus", ".rm", ".rmvb", ".vob", ".wav", ".webm", ".wma", ".wmv",
    }
)
OUTPUT_FORMATS = ("md", "txt", "srt", "vtt", "json")
SILENT_PEAK_DBFS = -60.0


@dataclass(frozen=True)
class ModelCatalogEntry:
    label: str
    repo_id: str
    note: str


MODEL_CATALOG = (
    ModelCatalogEntry(
        "日本語 Large V2（推奨）",
        "zh-plus/faster-whisper-large-v2-japanese-5k-steps",
        "日本語向けに追加学習された高精度モデル",
    ),
    ModelCatalogEntry(
        "Large V3 Turbo",
        "Systran/faster-whisper-large-v3-turbo",
        "精度と速度のバランスに優れた多言語モデル",
    ),
    ModelCatalogEntry(
        "Large V3",
        "Systran/faster-whisper-large-v3",
        "高精度な多言語モデル（VRAM使用量大）",
    ),
    ModelCatalogEntry(
        "Medium",
        "Systran/faster-whisper-medium",
        "中程度のVRAMで使える多言語モデル",
    ),
    ModelCatalogEntry(
        "Small",
        "Systran/faster-whisper-small",
        "軽量で高速な多言語モデル",
    ),
)


@dataclass(frozen=True)
class LocalModel:
    name: str
    path: Path


@dataclass(frozen=True)
class SegmentData:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class AudioLevel:
    peak: float
    rms: float
    duration: float

    @property
    def is_silent(self) -> bool:
        return self.peak < 10 ** (SILENT_PEAK_DBFS / 20)


def measure_audio_level(wav_path: Path) -> AudioLevel:
    import numpy as np

    with wave.open(str(wav_path), "rb") as wav:
        frames = wav.getnframes()
        if frames == 0:
            return AudioLevel(0.0, 0.0, 0.0)
        samples = np.frombuffer(wav.readframes(frames), dtype="<i2").astype(np.float64) / 32768.0
        duration = frames / wav.getframerate()
    return AudioLevel(float(np.abs(samples).max()), float(np.sqrt(np.mean(samples**2))), duration)


def available_model_roots() -> list[Path]:
    return [
        Path(drive) / "WakeUpMoji" / "models"
        for drive in ("E:\\", "D:\\")
        if Path(drive).exists()
    ]


def default_model_root() -> Path:
    roots = available_model_roots()
    if not roots:
        raise RuntimeError("E: または D: ドライブが必要です。")
    return max(roots, key=lambda path: shutil.disk_usage(path.anchor).free)


def model_directory_name(repo_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "--", repo_id).strip("-_")


def model_download_path(root: Path, repo_id: str) -> Path:
    resolved_root = root.resolve()
    allowed = {path.resolve() for path in available_model_roots()}
    if resolved_root not in allowed:
        raise ValueError("モデル保存先は E:\\WakeUpMoji\\models または D:\\WakeUpMoji\\models に限定されています。")
    return resolved_root / model_directory_name(repo_id)


def is_faster_whisper_model(path: Path) -> bool:
    return path.is_dir() and (path / "model.bin").is_file() and (path / "config.json").is_file()


def discover_models(roots: Iterable[Path] | None = None) -> list[LocalModel]:
    found: list[LocalModel] = []
    for root in roots or available_model_roots():
        if not root.exists():
            continue
        for child in root.iterdir():
            if is_faster_whisper_model(child):
                found.append(LocalModel(child.name.replace("--", "/"), child.resolve()))
    return sorted(found, key=lambda model: model.name.casefold())


def is_supported_media(path: Path) -> bool:
    return path.is_file() and path.suffix.casefold() in MEDIA_EXTENSIONS


def collect_media_paths(paths: Iterable[Path]) -> list[Path]:
    collected: dict[str, Path] = {}
    for raw_path in paths:
        path = raw_path.resolve()
        candidates = path.rglob("*") if path.is_dir() else (path,)
        for candidate in candidates:
            if is_supported_media(candidate):
                collected[str(candidate).casefold()] = candidate
    return sorted(collected.values(), key=lambda item: str(item).casefold())


def output_path_for(source: Path, output_format: str, output_dir: Path | None = None) -> Path:
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(f"未対応の出力形式です: {output_format}")
    directory = output_dir.resolve() if output_dir else source.resolve().parent
    return directory / f"{source.stem}.{output_format}"


def format_timestamp(seconds: float, *, srt: bool = False) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    separator = "," if srt else "."
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def render_transcript(
    source: Path,
    model_name: str,
    language: str,
    duration: float,
    segments: Sequence[SegmentData],
    output_format: str,
) -> str:
    if output_format == "txt":
        return "\n".join(segment.text for segment in segments) + "\n"
    if output_format == "srt":
        blocks = [
            f"{index}\n{format_timestamp(segment.start, srt=True)} --> "
            f"{format_timestamp(segment.end, srt=True)}\n{segment.text}"
            for index, segment in enumerate(segments, start=1)
        ]
        return "\n\n".join(blocks) + "\n"
    if output_format == "vtt":
        cues = [
            f"{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}\n{segment.text}"
            for segment in segments
        ]
        return "WEBVTT\n\n" + "\n\n".join(cues) + "\n"
    if output_format == "json":
        data = {
            "source": source.name,
            "model": model_name,
            "language": language,
            "duration": duration,
            "segments": [asdict(segment) for segment in segments],
        }
        return json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    lines = [
        f"# {source.stem}", "", f"- Source: `{source.name}`", f"- Model: `{model_name}`",
        f"- Language: `{language}`", f"- Duration: `{duration:.2f}s`", "", "## Transcript", "",
    ]
    lines.extend(segment.text for segment in segments)
    lines.extend(["", "## Segments", ""])
    lines.extend(
        f"- [{format_timestamp(segment.start)} - {format_timestamp(segment.end)}] {segment.text}"
        for segment in segments
    )
    return "\n".join(lines) + "\n"


def ffmpeg_path() -> str:
    executable = shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError("FFmpegが見つかりません。FFmpegをインストールしてPATHに追加してください。")
    return executable


def has_nvidia_gpu() -> bool:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return False
    result = subprocess.run(
        [executable, "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        text=True,
        timeout=5,
        check=False,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def configure_cuda_dll_paths() -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    purelib = Path(sysconfig.get_paths()["purelib"])
    nvidia_root = purelib / "nvidia"
    if not nvidia_root.exists():
        return
    dll_dirs = [path for path in nvidia_root.glob("*/bin") if path.is_dir()]
    for dll_dir in dll_dirs:
        os.add_dll_directory(str(dll_dir))
    if dll_dirs:
        os.environ["PATH"] = os.pathsep.join([*(str(path) for path in dll_dirs), os.environ.get("PATH", "")])
