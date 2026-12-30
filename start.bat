@echo off
setlocal enabledelayedexpansion

REM Always run from the repository root
cd /d "%~dp0"

if "%HOST%"=="" set "HOST=127.0.0.1"
if "%PORT%"=="" set "PORT=8000"
set "APP_URL=http://%HOST%:%PORT%/"
set "VENV_DIR=.venv"
set "DEPS_STAMP=%VENV_DIR%\.deps_stamp"

echo ==================================================
echo   AI Agent Builder - One-Click Launcher (Windows)
echo ==================================================

REM 1. Pick Python interpreter
where py >nul 2>&1
if %errorlevel%==0 (
    set "PYTHON_BIN=py -3"
) else (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PYTHON_BIN=python"
    ) else (
        echo ERROR: Python 3.11+ was not found on PATH.
        pause
        exit /b 1
    )
)

REM 2. Create virtual environment if missing
if not exist "%VENV_DIR%" (
    echo [1/4] Creating virtual environment (.venv)...
    %PYTHON_BIN% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment.
        pause
        exit /b 1
    )
) else (
    echo [1/4] Using existing virtual environment (.venv).
)

set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "VENV_PIP=%VENV_DIR%\Scripts\pip.exe"

REM 3. Install dependencies on first run (or delete .venv\.deps_stamp to refresh)
if not exist "%DEPS_STAMP%" (
    echo [2/4] Installing dependencies from requirements.txt (first run may take a few minutes)...
    "%VENV_PIP%" install --upgrade pip -q
    "%VENV_PIP%" install -r requirements.txt
    if errorlevel 1 (
        echo ERROR: Dependency installation failed.
        pause
        exit /b 1
    )
    type nul > "%DEPS_STAMP%"
) else (
    echo [2/4] Dependencies already installed.
)

REM 4. Ensure .env exists
if not exist ".env" (
    if exist ".env.example" (
        echo [3/4] Creating .env from .env.example...
        copy /y ".env.example" ".env" >nul
    )
) else (
    echo [3/4] Using existing .env configuration.
)

echo [4/4] Starting server...
echo.
echo   Chat UI:          %APP_URL%
echo   Learning Portal:  %APP_URL%learn/
echo   API Swagger Docs: %APP_URL%api/docs
echo.
echo   NOTE: Make sure LM Studio Local Server (port 1234) is running.
echo   Press Ctrl+C to stop the server.
echo ==================================================

REM 5. Auto-open browser shortly after startup
if not "%NO_OPEN%"=="1" (
    start "" cmd /c "timeout /t 2 /nobreak >nul & start \"\" \"%APP_URL%\""
)

REM 6. Start FastAPI server
"%VENV_PY%" -m uvicorn src.server:app --reload --host %HOST% --port %PORT%
endlocal
