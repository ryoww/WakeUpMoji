from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sysconfig
import threading
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence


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
MODEL_KIND_FASTER_WHISPER = "faster-whisper"
MODEL_KIND_QWEN_ASR = "qwen-asr"
QWEN_RUNTIME_ENV = "WAKEUPMOJI_QWEN_PYTHON"
LEVEL_BLOCK_FRAMES = 1 << 20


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
    ModelCatalogEntry(
        "Qwen3-ASR 1.7B（実験的）",
        "Qwen/Qwen3-ASR-1.7B-hf",
        "transformers形式の多言語モデル。別途Qwenランタイム（torch）の用意が必要です",
    ),
)


@dataclass(frozen=True)
class LocalModel:
    name: str
    path: Path
    kind: str = MODEL_KIND_FASTER_WHISPER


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


def language_candidates(language: str | None) -> tuple[str, ...] | None:
    if not language or "+" not in language:
        return None
    codes = tuple(language.split("+"))
    if len(set(codes)) != len(codes) or not all(re.fullmatch(r"[a-z]{2,3}", code) for code in codes):
        raise ValueError(f"言語の組み合わせを解釈できません: {language}")
    return codes


def measure_audio_level(wav_path: Path) -> AudioLevel:
    import numpy as np

    with wave.open(str(wav_path), "rb") as wav:
        frames = wav.getnframes()
        if frames == 0:
            return AudioLevel(0.0, 0.0, 0.0)
        rate = wav.getframerate()
        peak = 0.0
        square_sum = 0.0
        # How: block-wise accumulation keeps memory flat regardless of recording length.
        while True:
            raw = wav.readframes(LEVEL_BLOCK_FRAMES)
            if not raw:
                break
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
            peak = max(peak, float(np.abs(samples).max()))
            square_sum += float(np.dot(samples, samples))
    return AudioLevel(peak, float(np.sqrt(square_sum / frames)), frames / rate)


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


def _qwen_weights_present(path: Path) -> bool:
    index_path = path / "model.safetensors.index.json"
    if not index_path.is_file():
        return (path / "model.safetensors").is_file()
    try:
        weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map")
    except (OSError, ValueError, AttributeError):
        return False
    if not isinstance(weight_map, dict) or not weight_map:
        return False
    return all((path / str(shard)).is_file() for shard in set(weight_map.values()))


def is_qwen_asr_model(path: Path) -> bool:
    config_path = path / "config.json"
    if not path.is_dir() or not config_path.is_file() or (path / "model.bin").exists():
        return False
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # 壊れた config.json 1つでモデル一覧全体を落とさないため。
        return False
    if not isinstance(config, dict) or not str(config.get("model_type", "")).startswith("qwen3_asr"):
        return False
    # Why not: config.json だけが先に届く中断ダウンロードを、使えるモデルとして列挙しない。
    return _qwen_weights_present(path)


def detect_model_kind(path: Path) -> str | None:
    if is_faster_whisper_model(path):
        return MODEL_KIND_FASTER_WHISPER
    if is_qwen_asr_model(path):
        return MODEL_KIND_QWEN_ASR
    return None


def discover_models(roots: Iterable[Path] | None = None) -> list[LocalModel]:
    found: list[LocalModel] = []
    for root in roots or available_model_roots():
        if not root.exists():
            continue
        for child in root.iterdir():
            kind = detect_model_kind(child)
            if kind:
                found.append(LocalModel(child.name.replace("--", "/"), child.resolve(), kind))
    return sorted(found, key=lambda model: model.name.casefold())


def qwen_runtime_python() -> Path | None:
    override = os.environ.get(QWEN_RUNTIME_ENV)
    if override:
        candidate = Path(override)
        return candidate if candidate.is_file() else None
    for root in available_model_roots():
        venv = root.parent / "runtime" / ".venv"
        for relative in (Path("Scripts") / "python.exe", Path("bin") / "python"):
            candidate = venv / relative
            if candidate.is_file():
                return candidate
    return None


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


_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_PROCESS_SET_QUOTA_TERMINATE = 0x0100 | 0x0001
_SYNCHRONIZE = 0x00100000
_INFINITE = 0xFFFFFFFF


def _kernel32():
    import ctypes
    from ctypes import wintypes

    # Why not: ctypes.windll.kernel32 is shared process-wide, so setting argtypes on it clashes with other users.
    lib = ctypes.WinDLL("kernel32", use_last_error=True)
    lib.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    lib.CreateJobObjectW.restype = wintypes.HANDLE
    lib.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    lib.SetInformationJobObject.restype = wintypes.BOOL
    lib.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    lib.AssignProcessToJobObject.restype = wintypes.BOOL
    lib.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    lib.OpenProcess.restype = wintypes.HANDLE
    lib.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    lib.WaitForSingleObject.restype = wintypes.DWORD
    lib.CloseHandle.argtypes = [wintypes.HANDLE]
    lib.CloseHandle.restype = wintypes.BOOL
    lib.PeekNamedPipe.argtypes = [
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    lib.PeekNamedPipe.restype = wintypes.BOOL
    return lib


def _extended_limit_structure():
    import ctypes
    from ctypes import wintypes

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    return JOBOBJECT_EXTENDED_LIMIT_INFORMATION


def create_kill_on_close_job() -> int | None:
    if os.name != "nt":
        return None
    import ctypes

    lib = _kernel32()
    job = lib.CreateJobObjectW(None, None)
    if not job:
        return None
    info = _extended_limit_structure()()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not lib.SetInformationJobObject(
        job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS, ctypes.byref(info), ctypes.sizeof(info)
    ):
        lib.CloseHandle(job)
        return None
    return int(job)


def assign_process_to_job(job: int, process: subprocess.Popen) -> None:
    import ctypes

    lib = _kernel32()
    handle = lib.OpenProcess(_PROCESS_SET_QUOTA_TERMINATE, False, process.pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not lib.AssignProcessToJobObject(job, handle):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        lib.CloseHandle(handle)


def close_job(job: int | None) -> None:
    if job is None:
        return
    # How: KILL_ON_JOB_CLOSE means closing the last handle terminates every process in the job.
    _kernel32().CloseHandle(job)


def pipe_reader(fd: int) -> Callable[[], bytes | None] | None:
    if os.name != "nt":
        return None
    import ctypes
    import msvcrt
    from ctypes import wintypes

    try:
        handle = msvcrt.get_osfhandle(fd)
    except OSError:
        return None
    lib = _kernel32()

    def available() -> int | None:
        count = wintypes.DWORD(0)
        if not lib.PeekNamedPipe(handle, None, 0, None, ctypes.byref(count), None):
            return None
        return count.value

    if available() is None:
        return None

    def read_available() -> bytes | None:
        count = available()
        if count is None:
            return None
        # How: reading exactly the peeked count never blocks.
        return os.read(fd, count) if count else b""

    return read_available


def call_when_parent_exits(callback: Callable[[], None]) -> bool:
    if os.name != "nt":
        return False
    lib = _kernel32()
    handle = lib.OpenProcess(_SYNCHRONIZE, False, os.getppid())
    if not handle:
        return False

    def wait() -> None:
        try:
            if lib.WaitForSingleObject(handle, _INFINITE) == 0:
                callback()
        finally:
            lib.CloseHandle(handle)

    threading.Thread(target=wait, name="parent-watch", daemon=True).start()
    return True
