#!/usr/bin/env bash
# Build llama.cpp with CUDA (sm_87) in the GPU container, then quantize the official SmolVLM-256M
# f16 GGUF to Q4_K_M (ggml-org publishes only Q8_0 and f16; LiteVLA-Edge used Q4_K_M).
set -euo pipefail
cd "$(dirname "$0")/.."
D=.deps
[ -d $D/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git $D/llama.cpp
mkdir -p $D/smolvlm
for f in SmolVLM-256M-Instruct-f16.gguf mmproj-SmolVLM-256M-Instruct-f16.gguf; do
  [ -s $D/smolvlm/$f ] || curl -fL -o $D/smolvlm/$f https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/$f
done
./run-gpu.sh -- bash -c "
  set -e
  cmake -S $D/llama.cpp -B $D/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build $D/llama.cpp/build -j\$(nproc) --target llama-server llama-quantize 2>&1 | grep -E 'error|warning: unused' || true
  [ -s $D/smolvlm/SmolVLM-256M-Instruct-Q4_K_M.gguf ] || \
    $D/llama.cpp/build/bin/llama-quantize $D/smolvlm/SmolVLM-256M-Instruct-f16.gguf \
      $D/smolvlm/SmolVLM-256M-Instruct-Q4_K_M.gguf Q4_K_M 2>&1 | tail -2
"
ls -la $D/smolvlm $D/llama.cpp/build/bin/llama-server
