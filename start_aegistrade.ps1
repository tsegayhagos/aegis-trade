Set-Location -Path $PSScriptRoot
Write-Host "Starting AegisTrade Platform on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe -m uvicorn services.api_gateway.app:app --app-dir $PSScriptRoot --host 127.0.0.1 --port 8000
