.PHONY: help download build build-debug push privacy-check lint verify bench-compare bench-longctx bench-hw k8s-apply compose-up

IMAGE_NAME    ?= deepseek-v41-flash-sm80:latest
BASE_URL      ?= http://127.0.0.1:8000
MODEL_SRC_DIR ?= /data/huggingface/DeepSeek-V4.1-Flash-1214

help:
	@echo "DeepSeek-V4.1-Flash-1214 (4x A100 SM80) — Common Targets:"
	@echo "  make download       Download & verify official 48 safetensors shards (~476 GiB)"
	@echo "  make build          Build optimized production Docker image (patch baked in)"
	@echo "  make build-debug    Build production + optional debug SSH overlay image"
	@echo "  make compose-up     Launch with Docker Compose (requires .env)"
	@echo "  make k8s-apply      Apply Kubernetes manifests via Kustomize"
	@echo "  make verify         Run 5-stage functional verification against $(BASE_URL)"
	@echo "  make bench-compare  Run 5-round concurrency benchmark (c=4,8)"
	@echo "  make bench-longctx  Run 128K/256K/512K long-context + needle benchmark"
	@echo "  make bench-hw       Run GPU HBM/P2P/AllReduce hardware microbenchmark (stop vLLM first)"
	@echo "  make privacy-check  Scan repository for private IPs, SSH keys, and internal names"
	@echo "  make lint           Validate Python, shell scripts, and YAML syntax"

download:
	./scripts/download_weights.sh "$(MODEL_SRC_DIR)"

build:
	IMAGE_NAME=$(IMAGE_NAME) ./docker/build.sh

build-debug:
	IMAGE_NAME=$(IMAGE_NAME) BUILD_DEBUG=1 ./docker/build.sh

push:
	IMAGE_NAME=$(IMAGE_NAME) PUSH=1 ./docker/build.sh

compose-up:
	docker compose -f deploy/docker-compose/docker-compose.yml up -d

k8s-apply:
	kubectl apply -k deploy/kubernetes

verify:
	python3 benchmarks/verify_functional.py --base-url $(BASE_URL)

bench-compare:
	python3 benchmarks/warmup.py --base-url $(BASE_URL) --streams 8
	python3 benchmarks/bench_compare.py --base-url $(BASE_URL) --streams 8,4 --rounds 5

bench-longctx:
	python3 benchmarks/bench_longctx.py --base-url $(BASE_URL) --lengths 128k,256k,512k

bench-hw:
	python3 benchmarks/bench_hw_collectives.py

privacy-check:
	python3 scripts/privacy_check.py .

lint: privacy-check
	python3 -m py_compile patches/*.py scripts/*.py benchmarks/*.py examples/*.py deploy/oci-standalone/*.py
	@for f in docker/*.sh scripts/*.sh examples/*.sh deploy/oci-standalone/*.sh; do bash -n "$$f"; done
	@echo "[lint] All checks passed."
