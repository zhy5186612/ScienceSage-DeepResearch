#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# ScienceSage Co-STORM — Backend Launcher
#
# Starts the FastAPI backend server (run_costorm_api.py).
# Works on macOS and Linux. No conda activation — caller is responsible
# for activating the correct Python environment before running this script.
#
# Local dev (Mac):   conda activate co_storm_env && ./scripts/run_backend.sh
# Docker:            Called directly — no conda needed, deps pre-installed
#
# Usage:
#   ./scripts/run_backend.sh                    # default: localhost:8000
#   PORT=9000 ./scripts/run_backend.sh          # custom port
#   HOST=0.0.0.0 ./scripts/run_backend.sh       # listen on all interfaces (Docker)
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BACKEND_SCRIPT="$REPO_ROOT/backend/run_costorm_api.py"
CERT_FILE="$REPO_ROOT/certs/full-mozilla-and-pg.pem"

# Set NODE_EXTRA_CA_CERTS for any subprocess that might need it
if [ -f "$CERT_FILE" ]; then
    export NODE_EXTRA_CA_CERTS="${NODE_EXTRA_CA_CERTS:-$CERT_FILE}"
    echo "[certs] NODE_EXTRA_CA_CERTS=$NODE_EXTRA_CA_CERTS"
fi

# Ensure the knowledge_storm package is importable
if ! python -c "import knowledge_storm" 2>/dev/null; then
    echo "[setup] Installing knowledge_storm in editable mode..."
    pip install -e "$REPO_ROOT"
fi

export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-8000}"

echo "[backend] Python: $(which python)"
echo "[backend] Starting FastAPI server on http://$HOST:$PORT ..."
python -u "$BACKEND_SCRIPT"