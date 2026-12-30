#!/usr/bin/env bash
set -euo pipefail

# Always run from the repository root, even when launched from Finder/Desktop
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
APP_URL="http://${HOST}:${PORT}/"
VENV_DIR="$ROOT_DIR/.venv"
DEPS_STAMP="$VENV_DIR/.deps_stamp"

echo "=================================================="
echo "  AI Agent Builder — One-Click Launcher"
echo "=================================================="

# 1. Pick Python interpreter
if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "ERROR: Python 3.11+ was not found on PATH."
  exit 1
fi

# 2. Create virtual environment if missing
if [ ! -d "$VENV_DIR" ]; then
  echo "[1/4] Creating virtual environment (.venv)..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
else
  echo "[1/4] Using existing virtual environment (.venv)."
fi

VENV_PY="$VENV_DIR/bin/python"
VENV_PIP="$VENV_DIR/bin/pip"

# 3. Install/sync dependencies only when needed
if [ ! -f "$DEPS_STAMP" ] || [ "$ROOT_DIR/requirements.txt" -nt "$DEPS_STAMP" ]; then
  echo "[2/4] Installing dependencies from requirements.txt (first run may take a few minutes)..."
  "$VENV_PIP" install --upgrade pip -q
  "$VENV_PIP" install -r "$ROOT_DIR/requirements.txt"
  touch "$DEPS_STAMP"
else
  echo "[2/4] Dependencies already up to date."
fi

# 4. Ensure .env exists
if [ ! -f "$ROOT_DIR/.env" ] && [ -f "$ROOT_DIR/.env.example" ]; then
  echo "[3/4] Creating .env from .env.example..."
  cp "$ROOT_DIR/.env.example" "$ROOT_DIR/.env"
else
  echo "[3/4] Using existing .env configuration."
fi

# 5. Friendly check for LM Studio local server (non-blocking)
LM_URL="$(grep -E '^LLM_BASE_URL=' "$ROOT_DIR/.env" 2>/dev/null | head -n1 | cut -d= -f2- || true)"
LM_URL="${LM_URL:-http://localhost:1234/v1}"
LM_MODELS_URL="${LM_URL%/}/models"

if command -v curl >/dev/null 2>&1; then
  if curl -fsS --max-time 2 "$LM_MODELS_URL" >/dev/null 2>&1; then
    echo "[4/4] LM Studio server detected at $LM_URL"
  else
    echo "[4/4] NOTE: Could not reach LLM server at $LM_URL yet."
    echo "      Start LM Studio -> Local Server (port 1234) with a model loaded."
    echo "      (The UI and Learning Portal will still open right away.)"
  fi
fi

echo ""
echo "  Chat UI:          $APP_URL"
echo "  Learning Portal:  ${APP_URL}learn/"
echo "  API Swagger Docs: ${APP_URL}api/docs"
echo ""
echo "  Press Ctrl+C to stop the server."
echo "=================================================="

# 6. Auto-open browser once the server is listening (best-effort)
if [ "${NO_OPEN:-0}" != "1" ]; then
  (
    for _ in $(seq 1 30); do
      if command -v curl >/dev/null 2>&1 && curl -fsS --max-time 1 "${APP_URL}api/health" >/dev/null 2>&1; then
        break
      fi
      sleep 0.5
    done
    if command -v open >/dev/null 2>&1; then
      open "$APP_URL" >/dev/null 2>&1 || true
    elif command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$APP_URL" >/dev/null 2>&1 || true
    fi
  ) &
fi

# 7. Start FastAPI server
exec "$VENV_PY" -m uvicorn src.server:app --reload --host "$HOST" --port "$PORT"
