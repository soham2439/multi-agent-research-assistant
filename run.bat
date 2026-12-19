@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    python -m venv .venv || exit /b 1
)
.venv\Scripts\python.exe -c "import folio.app, torch" >nul 2>&1
if errorlevel 1 (
    if not exist .venv\Scripts\pip.exe (
        .venv\Scripts\python.exe -m ensurepip || exit /b 1
    )
    .venv\Scripts\python.exe -m pip install -r requirements.txt || exit /b 1
)
set "options="
if exist .env set "options=--env-file .env"
echo Open http://127.0.0.1:8000
.venv\Scripts\python.exe -m uvicorn folio.app:app --host 127.0.0.1 --port 8000 %options%
