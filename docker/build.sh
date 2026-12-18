#!/usr/bin/env bash
# Reproducible image build & optional push helper
# Usage:
#   ./docker/build.sh                                    # build local image
#   IMAGE_NAME=ghcr.io/org/dsv41-sm80:v1 PUSH=1 ./docker/build.sh
#   BUILD_DEBUG=1 ./docker/build.sh                      # also build debug SSH overlay
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_IMAGE="${BASE_IMAGE:-canoziia/vllm-sm80@sha256:ef827782c11520b69839cd3896b8c5cc56fcb7ee9cd7f00cca0c322674c69e14}"
IMAGE_NAME="${IMAGE_NAME:-deepseek-v41-flash-sm80:latest}"
DEBUG_IMAGE_NAME="${DEBUG_IMAGE_NAME:-${IMAGE_NAME}-debug}"
PUSH="${PUSH:-0}"
BUILD_DEBUG="${BUILD_DEBUG:-0}"

echo "[build] Building production image: ${IMAGE_NAME}"
echo "[build] Base image: ${BASE_IMAGE}"
docker build \
  --platform linux/amd64 \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  -f "${REPO_ROOT}/docker/Dockerfile" \
  -t "${IMAGE_NAME}" \
  "${REPO_ROOT}"

if [ "${BUILD_DEBUG}" = "1" ]; then
  echo "[build] Building debug overlay image: ${DEBUG_IMAGE_NAME}"
  docker build \
    --platform linux/amd64 \
    --build-arg "PROD_IMAGE=${IMAGE_NAME}" \
    -f "${REPO_ROOT}/docker/Dockerfile.debug" \
    -t "${DEBUG_IMAGE_NAME}" \
    "${REPO_ROOT}"
fi

if [ "${PUSH}" = "1" ]; then
  echo "[build] Pushing ${IMAGE_NAME}..."
  docker push "${IMAGE_NAME}"
  if [ "${BUILD_DEBUG}" = "1" ]; then
    echo "[build] Pushing ${DEBUG_IMAGE_NAME}..."
    docker push "${DEBUG_IMAGE_NAME}"
  fi
fi

echo "[build] Done."
