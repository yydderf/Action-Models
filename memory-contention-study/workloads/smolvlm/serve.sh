#!/usr/bin/env bash
# SmolVLM-256M Q4_K_M on llama-server: GPU offload of every layer, n_ctx 512 (LiteVLA-Edge settings),
# one slot, host threads pinned to the VLA host-thread cores (8-9 in the core map).
#   smolvlm/serve.sh [--cpus 8-9] [--port 8080]
set -euo pipefail
cd "$(dirname "$0")/.."
cpus=8-9 port=8080
while [ $# -gt 0 ]; do case "$1" in --cpus) cpus=$2; shift 2;; --port) port=$2; shift 2;; *) break;; esac; done
D=.deps
exec ./run-gpu.sh --cpus "$cpus" --name mcs-smolvlm -- $D/llama.cpp/build/bin/llama-server \
  -m $D/smolvlm/SmolVLM-256M-Instruct-Q4_K_M.gguf --mmproj $D/smolvlm/mmproj-SmolVLM-256M-Instruct-f16.gguf \
  -ngl 99 -c 512 --parallel 1 -t 2 --host 127.0.0.1 --port "$port" --no-webui "$@"
