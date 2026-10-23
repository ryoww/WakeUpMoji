"""Qwen3-ASR inference worker.

Runs inside the optional torch runtime, not inside the frozen sidecar, and speaks
newline-delimited JSON over stdin/stdout:

    in   {"modelPath": ..., "device": "auto", "language": "ja"}
    out  {"type": "ready", "runtime": "CUDA / bfloat16"}
    in   {"wavPath": ..., "segments": [[start, end], ...]}
    out  {"type": "texts", "texts": [...]}

Closing stdin ends the worker.
"""

from __future__ import annotations

import gc
import json
import sys


BATCH_SIZE = 4
MAX_NEW_TOKENS = 384

# How: main() swaps stdout for stderr so library chatter never reaches the protocol stream.
_PROTOCOL = sys.stdout


def emit(**payload) -> None:
    _PROTOCOL.write(json.dumps(payload, ensure_ascii=True) + "\n")
    _PROTOCOL.flush()


def _load(model_path: str, target: str, dtype):
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_path, dtype=dtype, local_files_only=True
    ).to(target)
    model.eval()
    label = "CUDA / bfloat16" if target == "cuda" else "CPU / float32"
    return processor, model, label


def load_model(model_path: str, device: str):
    import torch

    cuda_available = torch.cuda.is_available()
    if device == "cuda" and not cuda_available:
        raise RuntimeError("CUDAを利用できません。GPUドライバとtorchのインストールを確認してください。")
    if device != "cpu" and cuda_available:
        fallback_message = ""
        try:
            return _load(model_path, "cuda", torch.bfloat16)
        except Exception as exc:
            if device == "cuda":
                raise
            fallback_message = f"GPUで読み込めなかったためCPUへ切り替えます: {type(exc).__name__}: {exc}"
        # Why not: freeing the GPU inside the except block would not work, the traceback still holds the model.
        emit(type="log", message=fallback_message)
        gc.collect()
        torch.cuda.empty_cache()
    return _load(model_path, "cpu", torch.float32)


def read_spans(wav_path: str, spans, sample_rate: int):
    import numpy as np
    import soundfile as sf

    audio, rate = sf.read(wav_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != sample_rate:
        raise RuntimeError(f"想定外のサンプリングレートです: {rate}")
    chunks = []
    for start, end in spans:
        head = max(0, int(float(start) * rate))
        tail = min(len(audio), int(float(end) * rate))
        chunk = audio[head:tail]
        # Why not: an empty slice would make the feature extractor fail for the whole batch.
        chunks.append(chunk if len(chunk) else np.zeros(rate // 10, dtype="float32"))
    return chunks


def transcribe(processor, model, chunks, language: str | None) -> tuple[list[str], list[str]]:
    import torch

    texts: list[str] = []
    languages: list[str] = []
    for offset in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[offset : offset + BATCH_SIZE]
        inputs = processor.apply_transcription_request(
            audio=batch,
            language=[language] * len(batch) if language else None,
        ).to(model.device, model.dtype)
        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
        generated = output_ids[:, inputs["input_ids"].shape[1] :]
        # How: the parsed form carries the language the model detected alongside the text.
        for item in processor.decode(generated, return_format="parsed"):
            texts.append(str(item.get("transcription") or ""))
            languages.append(str(item.get("language") or ""))
        emit(type="log", message=f"{min(offset + len(batch), len(chunks))}/{len(chunks)} 区間を文字起こししました")
    return texts, languages


def main() -> int:
    sys.stdout = sys.stderr
    for stream in (_PROTOCOL, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    try:
        init = json.loads(sys.stdin.readline())
        processor, model, runtime = load_model(str(init["modelPath"]), str(init.get("device", "auto")))
        language = init.get("language")
        sample_rate = int(processor.feature_extractor.sampling_rate)
        emit(type="ready", runtime=runtime)
    except ModuleNotFoundError as exc:
        emit(
            type="error",
            message=f"Qwenランタイムに {exc.name} が入っていません。scripts\\setup-qwen-runtime.ps1 を再実行してください。",
        )
        return 1
    except Exception as exc:
        emit(type="error", message=f"{type(exc).__name__}: {exc}")
        return 1

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            chunks = read_spans(str(request["wavPath"]), request.get("segments", []), sample_rate)
            texts, languages = transcribe(processor, model, chunks, language)
            emit(type="texts", texts=texts, languages=languages)
        except Exception as exc:
            emit(type="error", message=f"{type(exc).__name__}: {exc}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
