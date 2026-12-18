#!/usr/bin/env bash
# Real HTTP readiness/liveness probe for vLLM API server.
set -euo pipefail

PORT="${PORT:-8000}"
URL="http://127.0.0.1:${PORT}/health"

if command -v curl >/dev/null 2>&1; then
  exec curl -fsS --max-time 3 "${URL}" >/dev/null
else
  exec python3 -c "import urllib.request; urllib.request.urlopen('${URL}', timeout=3)"
fi
