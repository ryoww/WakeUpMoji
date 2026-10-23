# Builds the optional torch runtime that the Qwen3-ASR backend runs in.
# The runtime is deliberately kept out of the project venv and out of the sidecar
# exe: torch is roughly 2.9 GB and would make the onefile binary unusable.
param(
    [string]$Root,
    [string]$CudaIndex = "https://download.pytorch.org/whl/cu128"
)

$ErrorActionPreference = "Stop"

if (-not $Root) {
    $candidate = @("E:\", "D:\") | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $candidate) {
        throw "E: または D: ドライブが必要です。-Root で保存先を指定してください。"
    }
    $Root = Join-Path $candidate "WakeUpMoji\runtime"
}

$venv = Join-Path $Root ".venv"
$python = Join-Path $venv "Scripts\python.exe"

# $ErrorActionPreference = "Stop" はネイティブコマンドの終了コードを見ないため、自前で確かめる。
function Invoke-Native {
    param([string]$Command, [string[]]$Arguments)
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "コマンドが失敗しました（終了コード $LASTEXITCODE）: $Command $($Arguments -join ' ')"
    }
}

New-Item -ItemType Directory -Force -Path $Root | Out-Null
if (-not (Test-Path $python)) {
    Invoke-Native uv @("venv", "--python", "3.13", $venv)
}
Invoke-Native uv @("pip", "install", "--python", $python, "--index-url", $CudaIndex, "torch==2.11.0")
Invoke-Native uv @(
    "pip", "install", "--python", $python,
    "transformers==5.20.2", "accelerate==1.15.0", "soundfile==0.14.0", "numpy==2.5.4"
)

Invoke-Native $python @(
    "-c",
    "import torch, transformers; from transformers import AutoModelForMultimodalLM; print('torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())"
)

Write-Host ""
Write-Host "Qwenランタイムを作成しました: $python"
Write-Host "モデル保存先の隣に置いた場合はサイドカーが自動で見つけます。"
Write-Host "別の場所に置いた場合は環境変数 WAKEUPMOJI_QWEN_PYTHON にこのパスを設定してください。"
