#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# ScienceSage Co-STORM — Unified App Launcher
#
# Starts both the FastAPI backend and the Next.js frontend.
# Press Ctrl+C to shut down both gracefully.
#
# Usage:
#   ./scripts/run_app.sh                # backend + frontend dev server
#   ./scripts/run_app.sh --build        # backend + frontend production build/start
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

BACKEND_PID=""
FRONTEND_PID=""
CLEANING_UP=false

# ── kill_tree: recursively kill a process and all its descendants ────────────
kill_tree() {
    local pid=$1
    local sig=${2:-TERM}
    # Find children before killing the parent
    local children
    children=$(pgrep -P "$pid" 2>/dev/null)
    for child in $children; do
        kill_tree "$child" "$sig"
    done
    kill -"$sig" "$pid" 2>/dev/null
}

cleanup() {
    # Guard against being called multiple times
    if $CLEANING_UP; then
        return
    fi
    CLEANING_UP=true

    echo ""
    echo "[app] Shutting down..."

    # Send SIGTERM to entire process trees
    if [ -n "$BACKEND_PID" ] && kill -0 "$BACKEND_PID" 2>/dev/null; then
        echo "[app] Stopping backend (PID $BACKEND_PID)..."
        kill_tree "$BACKEND_PID" TERM
    fi
    if [ -n "$FRONTEND_PID" ] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
        echo "[app] Stopping frontend (PID $FRONTEND_PID)..."
        kill_tree "$FRONTEND_PID" TERM
    fi

    # Give processes a moment to exit gracefully
    sleep 2

    # Force-kill anything still alive
    if [ -n "$BACKEND_PID" ] && kill -0 "$BACKEND_PID" 2>/dev/null; then
        echo "[app] Force-killing backend..."
        kill_tree "$BACKEND_PID" 9
    fi
    if [ -n "$FRONTEND_PID" ] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
        echo "[app] Force-killing frontend..."
        kill_tree "$FRONTEND_PID" 9
    fi

    wait 2>/dev/null
    echo "[app] All processes stopped."
    exit 0
}

trap cleanup INT TERM

echo "[app] ════════════════════════════════════════════════════════════════"
echo "[app] Starting ScienceSage Co-STORM (backend + frontend)"
echo "[app] ════════════════════════════════════════════════════════════════"

# ── Backend ──────────────────────────────────────────────────────────────────
echo "[app] Launching backend..."
"$SCRIPT_DIR/run_backend.sh" &
BACKEND_PID=$!

# ── Frontend ─────────────────────────────────────────────────────────────────
echo "[app] Launching frontend..."
"$SCRIPT_DIR/run_frontend.sh" "$@" &
FRONTEND_PID=$!

echo "[app] Backend  PID = $BACKEND_PID"
echo "[app] Frontend PID = $FRONTEND_PID"
echo "[app] Press Ctrl+C to stop both."
echo "[app] ════════════════════════════════════════════════════════════════"

# ── Wait for either process to exit (macOS Bash 3.2 compatible) ─────────────
# Cannot use `wait -n` (Bash 4+ only). Poll both PIDs instead.
while true; do
    if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
        echo "[app] Backend exited. Stopping frontend..."
        break
    fi
    if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
        echo "[app] Frontend exited. Stopping backend..."
        break
    fi
    sleep 1
done

cleanup