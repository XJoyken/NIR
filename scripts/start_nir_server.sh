#!/usr/bin/env bash
set -euo pipefail

# Launches the local NIR + DDM FastAPI server (NLU v5 INT8 + DDM INT8 on CPU, ~3-6 ms/request)
# Used by Unreal Engine 5 UNIRBrainSubsystem in LocalHTTP mode (Phase 2A).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_UVICORN="$REPO_ROOT/venv/bin/uvicorn"

HOST="${1:-127.0.0.1}"
PORT="${2:-8000}"

if [[ ! -x "$VENV_UVICORN" ]]; then
    echo "[ERROR] uvicorn not found at $VENV_UVICORN. Activate venv and run: pip install -r requirements.txt" >&2
    exit 1
fi

echo "[NIR Brain Server] Starting FastAPI NLU v5 + DDM ONNX server on http://$HOST:$PORT ..."
cd "$REPO_ROOT/code"
exec "$VENV_UVICORN" web.app:app --host "$HOST" --port "$PORT"
