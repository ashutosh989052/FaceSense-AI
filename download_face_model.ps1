$ErrorActionPreference = "Stop"

$modelDirectory = Join-Path $PSScriptRoot "models"
$modelPath = Join-Path $modelDirectory "blaze_face_short_range.tflite"
$modelUrl = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
$expectedSha256 = "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"

New-Item -ItemType Directory -Force -Path $modelDirectory | Out-Null
Write-Host "Downloading MediaPipe BlazeFace model..."
Invoke-WebRequest -Uri $modelUrl -OutFile $modelPath

$actualSha256 = (Get-FileHash -Path $modelPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualSha256 -ne $expectedSha256) {
    Remove-Item -Force $modelPath
    throw "Model checksum verification failed. Expected $expectedSha256 but received $actualSha256"
}

Write-Host "Face detector model downloaded and verified: $modelPath" -ForegroundColor Green
