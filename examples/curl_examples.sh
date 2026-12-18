#!/usr/bin/env bash
# Copy-pasteable curl snippets for DeepSeek-V4.1-Flash-1214 OpenAI-compatible API.
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL="${SERVED_MODEL_NAME:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
AUTH_ARGS=()
if [ -n "${VLLM_API_KEY:-}" ]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${VLLM_API_KEY}")
fi

echo "=== 1. Health & Model List ==="
curl -fsS "${BASE_URL}/health" && echo "OK"
curl -fsS "${AUTH_ARGS[@]}" "${BASE_URL}/v1/models" | python3 -m json.tool

echo "=== 2. Fast Chat Completion (enable_thinking=false) ==="
curl -fsS "${AUTH_ARGS[@]}" -X POST "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Write a one-line Python quicksort.\"}],
    \"temperature\": 0,
    \"max_tokens\": 256,
    \"chat_template_kwargs\": {\"enable_thinking\": false}
  }" | python3 -m json.tool

echo "=== 3. Reasoning Mode (enable_thinking=true) ==="
curl -fsS "${AUTH_ARGS[@]}" -X POST "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"How many r's are in strawberry?\"}],
    \"temperature\": 0.6,
    \"max_tokens\": 512,
    \"chat_template_kwargs\": {\"enable_thinking\": true}
  }" | python3 -m json.tool
