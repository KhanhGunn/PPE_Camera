# Khởi chạy Label Studio local đọc trực tiếp ảnh từ thư mục data/
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$env:DEBUG = "false"
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = (Join-Path $ProjectRoot "data")

Write-Host "Document Root: $env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT"
Write-Host "Mở trình duyệt tại: http://localhost:8080"
& (Join-Path $ProjectRoot ".venv-label\Scripts\label-studio.exe") start
