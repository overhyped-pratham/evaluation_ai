$ErrorActionPreference = "Stop"

$Root = "E:\evalai"
$Venv = "$Root\.venv-cuda"
$CacheRoot = "$Root\.cache"
$PipCache = "$CacheRoot\pip"
$TmpDir = "$CacheRoot\tmp"
$HfHome = "$CacheRoot\huggingface"
$TorchHome = "$CacheRoot\torch"

New-Item -ItemType Directory -Force -Path $PipCache, $TmpDir, $HfHome, $TorchHome | Out-Null

$env:PIP_CACHE_DIR = $PipCache
$env:TMP = $TmpDir
$env:TEMP = $TmpDir
$env:HF_HOME = $HfHome
$env:TORCH_HOME = $TorchHome
$env:TRANSFORMERS_CACHE = "$HfHome\transformers"

if (-not (Test-Path "$Venv\Scripts\python.exe")) {
    python -m venv $Venv
}

$Py = "$Venv\Scripts\python.exe"
Write-Host "[1/3] Installing PyTorch CUDA 12.8 into $Venv (cache: $PipCache)..."
& $Py -m pip install --upgrade pip
& $Py -m pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128

Write-Host "[2/3] Installing EvalAI backend dependencies + transformers..."
& $Py -m pip install -r "$Root\backend\requirements.txt" "transformers>=4.48.0" "sentencepiece>=0.2.0"

Write-Host "[3/3] Verifying CUDA and TrOCR imports..."
& $Py -c "import torch, transformers; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); from transformers import TrOCRProcessor, VisionEncoderDecoderModel; print('TrOCR import: OK')"
