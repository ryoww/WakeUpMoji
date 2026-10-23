$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$binaryDirectory = Join-Path $projectRoot "src-tauri\binaries"
$targetTriple = (rustc --print host-tuple).Trim()
$outputPath = Join-Path $binaryDirectory "wakeupmoji-python-$targetTriple.exe"

New-Item -ItemType Directory -Force -Path $binaryDirectory | Out-Null
Push-Location $projectRoot
try {
    uv sync --group dev
    # The Qwen worker ships as source and runs in the external torch runtime,
    # so torch and transformers must never be pulled into the binary.
    uv run pyinstaller --noconfirm --clean --onefile --name wakeupmoji-python `
        --collect-all faster_whisper `
        --collect-all ctranslate2 `
        --collect-all hf_xet `
        --collect-all tokenizers `
        --add-data "python\wakeupmoji\qwen_worker.py;." `
        --exclude-module torch `
        --exclude-module transformers `
        --exclude-module accelerate `
        --paths python `
        python\wakeupmoji\cli.py
    Copy-Item -Force (Join-Path $projectRoot "dist\wakeupmoji-python.exe") $outputPath
}
finally {
    Pop-Location
}

Write-Host "Sidecar built: $outputPath"
