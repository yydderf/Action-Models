#!/usr/bin/env bash
# Run a command in a GPU container (the gr00t-orin image: CUDA 13.2, TensorRT 10.16).
# Runs as your user with the video group added, so CUDA works and output files are yours.
#
#   ./run-gpu.sh [--cpus LIST] [--name NAME] -- <command> [args...]
#   ./run-gpu.sh --cpus 2 -- build/bin/gpu_aggressor --duration 10
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
study="$(cd "$here/.." && pwd)"
image="${MCS_GPU_IMAGE:-gr00t-orin}"
cpus="" name=""
while [ $# -gt 0 ]; do
  case "$1" in
    --cpus) cpus="$2"; shift 2 ;;
    --name) name="$2"; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { echo "usage: $0 [--cpus LIST] [--name NAME] -- command..." >&2; exit 2; }
video_gid="$(getent group video | cut -d: -f3)"
args=(--rm --init --runtime nvidia --net host --ipc host
      --user "$(id -u):$(id -g)" --group-add "$video_gid"
      --ulimit memlock=-1 --cap-add SYS_NICE
      -e HOME=/tmp
      -e LD_LIBRARY_PATH=/opt/gr00t-venv/lib/python3.12/site-packages/tensorrt_libs:/opt/mcs-glvnd:/usr/lib/aarch64-linux-gnu/tegra-egl
      -v "$study:$study" -w "$PWD" --entrypoint "")
# NvBufSurface needs EGL. The image has NVIDIA's EGL driver (tegra-egl) but not the glvnd loader,
# so the host's loader libraries are mounted read-only.
for lib in libEGL.so.1 libGLdispatch.so.0; do
  args+=(-v "$(readlink -f /usr/lib/aarch64-linux-gnu/$lib):/opt/mcs-glvnd/$lib:ro")
done
[ -n "$cpus" ] && args+=(--cpuset-cpus "$cpus")
[ -n "$name" ] && args+=(--name "$name")
[ -t 0 ] && args+=(-it)
exec docker run "${args[@]}" "$image" "$@"
