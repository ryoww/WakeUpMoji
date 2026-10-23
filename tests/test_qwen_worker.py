from __future__ import annotations

import io
import json
import sys
from types import ModuleType

import pytest

from wakeupmoji import qwen_worker


class FakeModel:
    def __init__(self) -> None:
        self.moved_to: list[str] = []
        self.evaluating = False

    def to(self, target: str):
        self.moved_to.append(target)
        if target == "cuda":
            raise RuntimeError("CUDA out of memory")
        return self

    def eval(self) -> None:
        self.evaluating = True


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    """CUDA is reported available, but moving the model onto it fails."""
    model = FakeModel()
    torch = ModuleType("torch")
    torch.bfloat16 = "bfloat16"
    torch.float32 = "float32"
    torch.cuda = ModuleType("torch.cuda")
    torch.cuda.is_available = lambda: True
    torch.cuda.empty_cache = lambda: None
    transformers = ModuleType("transformers")
    transformers.AutoProcessor = type(
        "AutoProcessor", (), {"from_pretrained": staticmethod(lambda *_a, **_k: object())}
    )
    transformers.AutoModelForMultimodalLM = type(
        "AutoModelForMultimodalLM", (), {"from_pretrained": staticmethod(lambda *_a, **_k: model)}
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    return model


def _events(protocol: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in protocol.getvalue().splitlines()]


def test_auto_device_falls_back_to_cpu_when_gpu_load_fails(
    monkeypatch: pytest.MonkeyPatch, fake_model: FakeModel
) -> None:
    """What label and log event result when device=auto cannot load the model onto the GPU."""
    protocol = io.StringIO()
    monkeypatch.setattr(qwen_worker, "_PROTOCOL", protocol)

    _processor, model, label = qwen_worker.load_model("model-dir", "auto")

    assert label == "CPU / float32"
    assert model is fake_model
    assert fake_model.evaluating
    events = _events(protocol)
    assert [event["type"] for event in events] == ["log"]
    assert "CPU" in events[0]["message"]


def test_cuda_device_propagates_gpu_load_failure(
    monkeypatch: pytest.MonkeyPatch, fake_model: FakeModel
) -> None:
    """What happens when device=cuda is explicitly requested and the GPU load fails."""
    monkeypatch.setattr(qwen_worker, "_PROTOCOL", io.StringIO())

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        qwen_worker.load_model("model-dir", "cuda")

    assert "cpu" not in fake_model.moved_to


def test_main_tells_user_to_rerun_setup_when_torch_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What main reports when the runtime has no torch installed."""
    protocol = io.StringIO()
    monkeypatch.setattr(qwen_worker, "_PROTOCOL", protocol)
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    init = {"modelPath": "model-dir", "device": "auto", "language": "ja"}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(init) + "\n"))
    monkeypatch.setitem(sys.modules, "torch", None)

    assert qwen_worker.main() == 1

    events = _events(protocol)
    assert events[-1]["type"] == "error"
    assert "setup-qwen-runtime.ps1" in events[-1]["message"]
