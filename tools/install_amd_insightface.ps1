$ErrorActionPreference = "Stop"

$projectDirectory = Split-Path -Parent $PSScriptRoot
$python = "C:\Users\chana\yolo-venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "YOLO virtual environment was not found at $python"
}

Write-Host "Installing AMD DirectML face-recognition dependencies..."
& $python -m pip uninstall -y onnxruntime
& $python -m pip install --force-reinstall --no-deps onnxruntime-directml==1.24.4
& $python -m pip install -r (Join-Path $projectDirectory "requirements_amd.txt")
& $python -m pip install --no-deps insightface==2.1
& $python -c "import insightface, onnxruntime as ort; print('InsightFace import: OK'); print('ONNX providers:', ort.get_available_providers())"

Write-Host "Complete. DirectML must appear in the ONNX providers list."
