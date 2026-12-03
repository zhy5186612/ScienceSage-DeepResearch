#!/bin/bash
# ============================================================================
# ScienceSage DeepResearch — container entrypoint
# ----------------------------------------------------------------------------
# 1. Replace the build-time NEXT_PUBLIC_API_BASE placeholder inside the
#    pre-built Next.js bundle with the runtime value (so the same image works
#    for local Mac testing and for the production server).
# 2. Hand off to supervisord, which runs the FastAPI backend and the Next.js
#    frontend together.
# ============================================================================
set -euo pipefail

: "${NEXT_PUBLIC_API_BASE:=http://localhost:8000}"
: "${FRONTEND_PORT:=3000}"
: "${HOST:=0.0.0.0}"
: "${PORT:=8000}"

PLACEHOLDER="__NEXT_PUBLIC_API_BASE_PLACEHOLDER__"
NEXT_DIR="/app/frontend/.next"

echo "[entrypoint] HOST=$HOST  PORT=$PORT  FRONTEND_PORT=$FRONTEND_PORT"
echo "[entrypoint] NEXT_PUBLIC_API_BASE=$NEXT_PUBLIC_API_BASE"

if [ -d "$NEXT_DIR" ]; then
    echo "[entrypoint] Substituting $PLACEHOLDER -> $NEXT_PUBLIC_API_BASE in $NEXT_DIR ..."
    # Restrict to text-y files Next.js may have inlined the value into.
    grep -rl --include="*.js" --include="*.html" --include="*.json" \
        "$PLACEHOLDER" "$NEXT_DIR" 2>/dev/null \
        | xargs -r sed -i "s|${PLACEHOLDER}|${NEXT_PUBLIC_API_BASE}|g" || true
else
    echo "[entrypoint] WARN: $NEXT_DIR not found; skipping substitution."
fi

# Make HOST/PORT/FRONTEND_PORT visible to supervisord child processes
export HOST PORT FRONTEND_PORT NEXT_PUBLIC_API_BASE

echo "[entrypoint] Starting supervisord ..."
exec /usr/bin/supervisord -c /etc/supervisor/conf.d/ss_deepresearch.conf