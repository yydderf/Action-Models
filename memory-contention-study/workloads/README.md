# Phase 1 workloads

Every workload runs on the Orin from local inputs, at a fixed rate, pinned to its cores in the core
map, and writes one `jobs.csv` row per job in the same format (`common/jobs.h`):

```
workload,job_id,t_release,t_start,t_end,deadline,missed,dropped
```

Times are `CLOCK_MONOTONIC` ns, the same clock as `perf record -k CLOCK_MONOTONIC`, Nsight Systems
and the replay client. Records live in preallocated, locked memory and are written at exit, so
logging adds no I/O during a run. A *dropped* job is a release skipped because the previous job
overran past it (a sensor's 1-deep buffer overwritten); it counts as a miss.

| Workload | Binary | Cores | Rate, deadline | Engines |
| --- | --- | --- | --- | --- |
| Control loop | `build/bin/control_loop` | 4 | 1 kHz, 1 ms | CPU |
| Camera pipeline | `build/bin/camera_pipeline` (container) | 5-6 | 30 Hz, 33 ms | VIC (or CPU) + GPU |
| Lidar pipeline | `build/bin/lidar_pipeline` | 7, 10-11 | 10 Hz, 100 ms | CPU |
| π0.5 / GR00T | `../replay/replay.py run` (client on 3) | servers 8-9 | back to back, chunk time | GPU + CPU |
| SmolVLM-256M | `smolvlm/serve.sh` + `smolvlm/smolvlm_client.py` | 8-9, client 3 | back to back, 150 ms | GPU |
| CPU aggressor | `build/bin/cpu_aggressor` | 0-2 | 0-100% of peak | CPU |
| GPU aggressor | `build/bin/gpu_aggressor` (container) | host thread 2 | 0-100% of peak | GPU |
| GPU compute hog | `build/bin/gpu_aggressor --mode compute` | host thread 2 | continuous | GPU |

## Build

```bash
./fetch-deps.sh     # once: VIC and TensorRT headers unpacked from NVIDIA's .debs (no install), KITTI drive 0005
make                # host: control_loop, cpu_aggressor, lidar_pipeline
./build-cuda.sh     # GPU container: gpu_aggressor, camera_pipeline

# camera model: YOLO11n -> ONNX (in the container, which already has PyTorch), then a TensorRT FP16 engine
uv pip install --target .deps/pyext --python-version 3.12 --python-platform aarch64-unknown-linux-gnu \
    --no-deps ultralytics ultralytics-thop onnxslim
./run-gpu.sh -- bash -c 'cd .deps/yolo && PYTHONPATH=../pyext YOLO_CONFIG_DIR=/tmp /opt/gr00t-venv/bin/python ../../camera/export_yolo.py'
./run-gpu.sh -- /opt/gr00t-venv/bin/python camera/build_engine.py .deps/yolo/yolo11n.onnx build/yolo11n_fp16.engine

smolvlm/build.sh    # llama.cpp with CUDA, and SmolVLM-256M f16 -> Q4_K_M
```

The host has no CUDA toolkit and your user is not in the `video` group, so everything that touches
the GPU runs through `run-gpu.sh`. It starts the `gr00t-orin` image (CUDA 13.2, TensorRT 10.16) as
your user with the `video` group added, the given `--cpus`, and the host's glvnd EGL loader mounted
read-only (NvBufSurface needs EGL; the image has only NVIDIA's EGL driver).

## Run (examples)

```bash
K=.deps/kitti/2011_09_26/2011_09_26_drive_0005_sync/velodyne_points/data
build/bin/control_loop   --cpus 4 --duration 180 --out runs/<id>/control.csv
build/bin/lidar_pipeline --scans $K --cpus 7,10,11 --duration 180 --out runs/<id>/lidar.csv
./run-gpu.sh --cpus 5,6 -- build/bin/camera_pipeline --engine build/yolo11n_fp16.engine \
    --frame .deps/yolo/frame_1920x1080.nv12 --cpus 5,6 --duration 180 --out runs/<id>/camera.csv

build/bin/cpu_aggressor --cpus 0-2 --duration 10                       # Phase 0 CPU peak
build/bin/cpu_aggressor --cpus 0-2 --pct 50 --peak-gbps 24.8 --duration 180 --out runs/<id>/cpu_aggr.csv
./run-gpu.sh --cpus 2 -- build/bin/gpu_aggressor --duration 10          # Phase 0 GPU peak
./run-gpu.sh --cpus 2 -- build/bin/gpu_aggressor --pct 50 --peak-gbps 172 --duration 180 --out runs/<id>/gpu_aggr.csv
./run-gpu.sh --cpus 2 -- build/bin/gpu_aggressor --mode compute --duration 180

smolvlm/serve.sh --cpus 8-9 &
smolvlm/smolvlm_client.py --recording ../robolab-recordings-20261205/pi05 --cpus 3 --duration 180 --out runs/<id>/smolvlm
```

## What each workload does

- **Control loop**: a Franka Panda tracking a circular end-effector path. Per cycle: forward
  kinematics, a damped-least-squares IK step, and a safety filter that rolls the step forward
  (`--lookahead`) and looks up `--points` per link in an 8 MB distance field. The ESDF lookups and
  a 4 MB telemetry ring are its DRAM traffic. `--grid-mb 0.25` makes it cache-resident (Phase 4).
- **Camera pipeline**: a 1080p NV12 frame from a ring of `--capture-buffers` (so each read misses
  cache, as a fresh ISP frame would), letterboxed to 640×640 on the VIC through NvBufSurfTransform
  into a surface CUDA reads in place (EGL interop), normalized, YOLO11n FP16 in TensorRT, decode on
  the GPU, NMS on the CPU. `--preproc cpu` does the letterbox on the CPU threads instead.
- **Lidar pipeline**: KITTI raw drive 0005 (154 HDL-64 scans, ~122k points each, 286 MB in RAM)
  replayed at 10 Hz in a loop. Voxel downsample (0.1 m), RANSAC ground plane, Euclidean clustering
  (0.5 m). The first CPU runs the job loop and clustering; voxel and RANSAC split across all CPUs.
- **Aggressors**: token-bucket rate limiters. The CPU one runs STREAM triad per thread and counts
  bytes the STREAM way (24 B/element; DRAM sees ~32 B with write-allocate). The GPU one copies
  between two 1 GB buffers and counts read + write. Both write delivered GB/s once a second; use the
  delivered value, not the setpoint, on every x-axis. `--gbps 0` is unlimited: the Phase 0 peaks.
- **SmolVLM-256M**: llama-server with every layer on the GPU, n_ctx 512, ≤ 12 tokens per answer.
  Frames are the RoboLab exterior camera images from the π0.5 recording, PNG-encoded at start-up.
  The prompt cache is off, so every request encodes its image, as a new frame would.

## Measured on this board (alone, JetPack R39.2.1, MAXN, EMC 3199 MHz)

| Workload | Result |
| --- | --- |
| CPU aggressor, unlimited | 24.8 GB/s on CPUs 0-2; ~25 GB/s from any one cluster; 71 GB/s from all 12 cores (STREAM triad). 10 GB/s setpoint delivers 10.00 |
| GPU aggressor, unlimited | 172 GB/s (copy, read + write); 30 GB/s setpoint delivers 29.6 |
| GPU compute hog | 4.3 TFLOP/s FP32 |
| Control loop | 11 µs p50 per 1 ms cycle, 0 misses |
| Camera, VIC / CPU preprocessing | 3.8 / 4.7 ms per frame, 0 misses; detections match the Ultralytics reference |
| Lidar | 27.6 ms p50, 30.1 ms p99 per scan, 0 misses; 122k → 57k (voxel) → 35k (ground removed) points, ~228 clusters |
| SmolVLM-256M Q4_K_M | 141 ms p50, 162 ms p99 (image encode 110 ms, decode 15 ms), std 7.3 ms; 15% miss the 150 ms deadline |
