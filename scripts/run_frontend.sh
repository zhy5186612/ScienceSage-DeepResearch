#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# ScienceSage Co-STORM — Frontend Launcher
#
# Starts the Next.js React frontend with corporate CA certs.
# Works on macOS and Linux. Resolves cert path to an absolute path at runtime.
#
# Usage:
#   ./scripts/run_frontend.sh              # default: npm run dev
#   ./scripts/run_frontend.sh --build      # run production build then start
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
FRONTEND_DIR="$REPO_ROOT/frontend"
CERT_FILE="$REPO_ROOT/certs/full-mozilla-and-pg.pem"

# Set NODE_EXTRA_CA_CERTS if the cert file exists and the var is not already set
if [ -f "$CERT_FILE" ]; then
    export NODE_EXTRA_CA_CERTS="${NODE_EXTRA_CA_CERTS:-$CERT_FILE}"
    echo "[certs] NODE_EXTRA_CA_CERTS=$NODE_EXTRA_CA_CERTS"
else
    echo "[certs] Warning: $CERT_FILE not found. Node.js may fail behind corporate proxy."
fi

cd "$FRONTEND_DIR"

# Install dependencies if node_modules is missing
if [ ! -d "node_modules" ]; then
    echo "[npm] Installing dependencies..."
    npm install --legacy-peer-deps
fi

if [ "${1:-}" = "--build" ]; then
    echo "[next] Building for production..."
    npm run build
    echo "[next] Starting production server..."
    npm run start
else
    echo "[next] Starting development server on http://localhost:3000 ..."
    npm run dev
fi