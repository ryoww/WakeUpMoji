from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path
from typing import Any

from wakeupmoji.core import (
    MODEL_CATALOG,
    available_model_roots,
    collect_media_paths,
    discover_models,
    model_download_path,
)
from wakeupmoji.transcriber import Transcriber, TranscriptionOptions


def emit(event_type: str, **payload: Any) -> None:
    print(json.dumps({"type": event_type, **payload}, ensure_ascii=True), flush=True)


def read_request() -> dict[str, Any]:
    binary_stdin = getattr(sys.stdin, "buffer", None)
    line = binary_stdin.readline().decode("utf-8") if binary_stdin else sys.stdin.readline()
    if not line:
        raise ValueError("リクエストが標準入力へ送られていません。")
    request = json.loads(line)
    if not isinstance(request, dict):
        raise ValueError("リクエストはJSONオブジェクトである必要があります。")
    return request


def configure_hf_token(token_paths: list[Path] | None = None) -> Path | None:
    if os.environ.get("HF_TOKEN"):
        return None

    candidates = token_paths or [
        Path.cwd() / "token",
        Path.home() / "Documents" / "WakeUpMoji" / "token",
    ]
    for token_path in candidates:
        if not token_path.is_file():
            continue
        token = token_path.read_text(encoding="utf-8").strip()
        if not token.startswith("hf_") or any(character.isspace() for character in token):
            raise ValueError("tokenファイルには単一行のHugging Faceトークンを指定してください。")
        os.environ["HF_TOKEN"] = token
        return token_path
    return None


def list_models() -> None:
    emit(
        "models",
        models=[{"name": model.name, "path": str(model.path)} for model in discover_models()],
        roots=[str(root) for root in available_model_roots()],
        catalog=[
            {"label": item.label, "repoId": item.repo_id, "note": item.note}
            for item in MODEL_CATALOG
        ],
    )


def diagnostics() -> None:
    import hf_xet
    from huggingface_hub.file_download import is_xet_available

    xet_version = importlib.metadata.version("hf-xet")

    emit(
        "diagnostics",
        xetAvailable=is_xet_available(),
        xetVersion=xet_version,
        xetDistributionVersion=xet_version,
        xetModule=str(Path(hf_xet.__file__).resolve()),
    )


def scan_paths() -> None:
    request = read_request()
    paths = collect_media_paths(Path(value) for value in request.get("paths", []))
    emit("paths", paths=[str(path) for path in paths])


def download_model() -> None:
    request = read_request()
    repo_id = str(request["repoId"])
    root = Path(str(request["root"]))
    target = model_download_path(root, repo_id)
    target.mkdir(parents=True, exist_ok=True)
    token_path = configure_hf_token()
    if token_path:
        emit("log", message="Hugging Faceの認証情報を読み込みました。")
    emit("log", message=f"{repo_id} を {target} にダウンロードしています")
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo_id, local_dir=target)
    emit("download-complete", path=str(target))


def transcribe() -> None:
    request = read_request()
    inputs = [Path(value).resolve() for value in request.get("inputs", [])]
    if not inputs:
        raise ValueError("入力ファイルがありません。")
    options = TranscriptionOptions(
        model_path=Path(str(request["modelPath"])),
        language=request.get("language"),
        output_format=str(request.get("outputFormat", "md")),
        output_dir=Path(request["outputDir"]) if request.get("outputDir") else None,
        device=str(request.get("device", "auto")),
        enhance_speech=bool(request.get("enhanceSpeech", False)),
        overwrite=bool(request.get("overwrite", False)),
    )
    worker = Transcriber(
        options,
        lambda message: emit("log", message=message),
        lambda value, file_name: emit("progress", value=value, fileName=file_name),
    )
    outputs = worker.run(inputs)
    emit("transcription-complete", outputs=[str(path) for path in outputs], silent=worker.silent_sources)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(prog="wakeupmoji-python")
    parser.add_argument(
        "command",
        choices=("list-models", "diagnostics", "scan", "download-model", "transcribe"),
    )
    args = parser.parse_args()
    try:
        {
            "list-models": list_models,
            "diagnostics": diagnostics,
            "scan": scan_paths,
            "download-model": download_model,
            "transcribe": transcribe,
        }[args.command]()
        return 0
    except Exception as exc:
        emit("error", message=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
