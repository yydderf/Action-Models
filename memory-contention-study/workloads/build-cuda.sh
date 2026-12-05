#!/usr/bin/env bash
# Build the CUDA/TensorRT workloads inside the GPU container (the host has no CUDA toolkit).
# Headers for VIC (NvBufSurfTransform) and TensorRT come from .deps/root, unpacked from NVIDIA's
# .debs by fetch-deps.sh; the libraries themselves come from the host via the NVIDIA runtime.
set -euo pipefail
cd "$(dirname "$0")"
[ -d .deps/root ] || ./fetch-deps.sh
mkdir -p build/bin
exec ./run-gpu.sh -- bash -c '
  set -e
  NVCC="nvcc -O3 -arch=sm_87 -std=c++17 -Xcompiler -Wall -Xcompiler -Wno-deprecated-declarations"
  $NVCC -o build/bin/gpu_aggressor aggressors/gpu_aggressor.cu -lpthread
  if [ -f camera/camera_pipeline.cu ]; then
    TRT=/opt/gr00t-venv/lib/python3.12/site-packages/tensorrt_libs
    MM=.deps/root/usr/src/jetson_multimedia_api/include
    $NVCC -o build/bin/camera_pipeline camera/camera_pipeline.cu \
      -I.deps/root/usr/include/aarch64-linux-gnu -I$MM \
      -L/usr/lib/aarch64-linux-gnu/nvidia -l:libnvbufsurface.so.1.0.0 -l:libnvbufsurftransform.so.1.0.0 \
      -L/opt/mcs-glvnd -l:libEGL.so.1 -L/opt/nvidia/l4t-gpu-libs/nvgpu -lcuda \
      -L$TRT -l:libnvinfer.so.10 -Xlinker -rpath=$TRT -lpthread
  fi
  ls -la build/bin
'
