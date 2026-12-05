// camera_pipeline: 30 Hz 1080p camera pipeline with a TensorRT detector, a victim and aggressor.
//
// Each job is one frame, released on a 30 Hz grid with a 33 ms deadline:
//   1. capture: the frame sits in one of --capture-buffers NV12 1920x1080 buffers (cycled, so each
//      frame is read from DRAM as a fresh ISP output would be). The image is fixed, so no
//      condition depends on content.
//   2. preprocess to a 640x640 RGBA letterbox: on the VIC (--preproc vic, default) through
//      NvBufSurfTransform into a surface CUDA reads in place, or on the CPU threads (--preproc cpu)
//      into pinned, GPU-mapped host memory
//   3. normalize to the engine's float32 CHW input (CUDA kernel)
//   4. YOLO11n inference (TensorRT FP16 engine)
//   5. decode on the GPU (score threshold, compacted into mapped host memory), NMS on the CPU
//
//   camera_pipeline --engine yolo11n_fp16.engine --frame frame_1920x1080.nv12 --cpus 5,6 --duration 180 --out jobs.csv
#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cudaEGL.h>
#include <cuda_runtime.h>
#include <getopt.h>
#include <nvbufsurface.h>
#include <nvbufsurftransform.h>
#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "../common/jobs.h"

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) {                                                                \
            fprintf(stderr, "camera: %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); \
            exit(1);                                                                            \
        }                                                                                       \
    } while (0)
#define NB(x)                                                          \
    do {                                                               \
        if ((x) != 0) {                                                \
            fprintf(stderr, "camera: %s failed (line %d)\n", #x, __LINE__); \
            exit(1);                                                   \
        }                                                              \
    } while (0)

static const int SRC_W = 1920, SRC_H = 1080, NET = 640;
static const int LB_H = NET * SRC_H / SRC_W;  // 360: letterboxed content height
static const int LB_TOP = (NET - LB_H) / 2;   // 140

struct Det { float x1, y1, x2, y2, score; int cls; };

// ----------------------------------------------------------------------------------- CUDA kernels

// RGBA8 (pitched) -> float32 CHW in [0, 1]
__global__ void normalize_kernel(const uint8_t *rgba, int pitch, float *out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= NET || y >= NET) return;
    const uint8_t *p = rgba + (size_t)y * pitch + x * 4;
    const float s = 1.0f / 255.0f;
    size_t plane = (size_t)NET * NET, i = (size_t)y * NET + x;
    out[i] = p[0] * s;
    out[plane + i] = p[1] * s;
    out[2 * plane + i] = p[2] * s;
}

// YOLO11 head output [1, 4 + C, A]: cx, cy, w, h, then class scores. Keep anchors above `conf`.
__global__ void decode_kernel(const float *out, int C, int A, float conf, Det *dets, int max_dets, int *count) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= A) return;
    float best = 0;
    int cls = 0;
    for (int c = 0; c < C; c++) {
        float s = out[(size_t)(4 + c) * A + a];
        if (s > best) { best = s; cls = c; }
    }
    if (best < conf) return;
    int k = atomicAdd(count, 1);
    if (k >= max_dets) return;
    float cx = out[a], cy = out[A + a], w = out[2 * A + a], h = out[3 * A + a];
    dets[k] = Det{cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, best, cls};
}

// ----------------------------------------------------------------------------------- CPU preprocess

// NV12 (BT.601 limited range) -> RGBA letterbox, bilinear on luma, nearest on chroma. Rows
// [y0, y1) of the 360-row content area.
static void cpu_preprocess_rows(const uint8_t *Y, const uint8_t *UV, int src_pitch, uint8_t *dst, int dst_pitch,
                                int y0, int y1) {
    const float sx = (float)SRC_W / NET, sy = (float)SRC_H / LB_H;
    for (int y = y0; y < y1; y++) {
        float fy = (y + 0.5f) * sy - 0.5f;
        int iy = std::max(0, std::min((int)fy, SRC_H - 2));
        float ty = fy - iy;
        const uint8_t *r0 = Y + (size_t)iy * src_pitch, *r1 = r0 + src_pitch;
        const uint8_t *uvr = UV + (size_t)(std::min((int)(fy + 0.5f), SRC_H - 1) / 2) * src_pitch;
        uint8_t *o = dst + (size_t)(y + LB_TOP) * dst_pitch;
        for (int x = 0; x < NET; x++) {
            float fx = (x + 0.5f) * sx - 0.5f;
            int ix = std::max(0, std::min((int)fx, SRC_W - 2));
            float tx = fx - ix;
            float l = (r0[ix] * (1 - tx) + r0[ix + 1] * tx) * (1 - ty) + (r1[ix] * (1 - tx) + r1[ix + 1] * tx) * ty;
            int cx = std::min((int)(fx + 0.5f), SRC_W - 1) & ~1;
            float u = uvr[cx] - 128.0f, v = uvr[cx + 1] - 128.0f, c = 1.164f * (l - 16.0f);
            auto clamp = [](float t) { return (uint8_t)std::max(0.0f, std::min(255.0f, t + 0.5f)); };
            o[4 * x + 0] = clamp(c + 1.596f * v);
            o[4 * x + 1] = clamp(c - 0.392f * u - 0.813f * v);
            o[4 * x + 2] = clamp(c + 2.017f * u);
            o[4 * x + 3] = 255;
        }
    }
}

// Helper threads for the CPU path; the job thread does its share too.
struct CpuPool {
    int n = 1;
    std::vector<pthread_t> th;
    pthread_barrier_t go, done;
    std::atomic<bool> quit{false};
    const uint8_t *Y = nullptr, *UV = nullptr;
    int src_pitch = 0, dst_pitch = 0;
    uint8_t *dst = nullptr;
    std::vector<int> cpus;
    void rows(int t) { cpu_preprocess_rows(Y, UV, src_pitch, dst, dst_pitch, LB_H * t / n, LB_H * (t + 1) / n); }
    static void *entry(void *p) {
        auto *a = (std::pair<CpuPool *, int> *)p;
        CpuPool *self = a->first;
        int t = a->second;
        delete a;
        mcs_pin_thread(self->cpus[t]);
        for (;;) {
            pthread_barrier_wait(&self->go);
            if (self->quit) return nullptr;
            self->rows(t);
            pthread_barrier_wait(&self->done);
        }
    }
    void start(const std::vector<int> &c) {
        cpus = c;
        n = (int)c.size();
        pthread_barrier_init(&go, nullptr, n);
        pthread_barrier_init(&done, nullptr, n);
        for (int t = 1; t < n; t++) {
            th.emplace_back();
            pthread_create(&th.back(), nullptr, entry, new std::pair<CpuPool *, int>(this, t));
        }
    }
    void run() {
        pthread_barrier_wait(&go);
        rows(0);
        pthread_barrier_wait(&done);
    }
    void stop() {
        if (n <= 1) return;
        quit = true;
        pthread_barrier_wait(&go);
        for (auto &t : th) pthread_join(t, nullptr);
    }
};

// ----------------------------------------------------------------------------------- TensorRT

class Logger : public nvinfer1::ILogger {
    void log(Severity s, const char *msg) noexcept override {
        if (s <= Severity::kWARNING) fprintf(stderr, "trt: %s\n", msg);
    }
};

static float iou(const Det &a, const Det &b) {
    float ix = std::max(0.0f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    float iy = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    float inter = ix * iy, ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return ua > 0 ? inter / ua : 0;
}

static int nms(Det *d, int n, float thr, std::vector<Det> &keep) {
    std::sort(d, d + n, [](const Det &a, const Det &b) { return a.score > b.score; });
    keep.clear();
    for (int i = 0; i < n; i++) {
        bool ok = true;
        for (auto &k : keep)
            if (k.cls == d[i].cls && iou(k, d[i]) > thr) { ok = false; break; }
        if (ok) keep.push_back(d[i]);
    }
    return (int)keep.size();
}

// ----------------------------------------------------------------------------------- main

static void usage() {
    fprintf(stderr,
            "usage: camera_pipeline --engine E --frame F.nv12 [--preproc vic|cpu] [--cpus 5,6] [--rate 30]\n"
            "                       [--deadline-ms 33.3] [--duration 180] [--capture-buffers 4] [--conf 0.25]\n"
            "                       [--warmup 30] [--out jobs.csv] [--print-dets]\n");
    exit(2);
}

int main(int argc, char **argv) {
    std::string engine_path, frame_path, preproc = "vic", cpus_s = "5,6";
    const char *out = nullptr;
    double rate = 30, deadline_ms = 0, duration = 10;
    float conf = 0.25f;
    int nbuf = 4, print_dets = 0;
    long warmup = 30;
    static option opts[] = {{"engine", 1, 0, 'e'},  {"frame", 1, 0, 'f'},       {"preproc", 1, 0, 'p'},
                            {"cpus", 1, 0, 'c'},    {"rate", 1, 0, 'r'},        {"deadline-ms", 1, 0, 'D'},
                            {"duration", 1, 0, 'd'}, {"capture-buffers", 1, 0, 'b'}, {"conf", 1, 0, 'C'},
                            {"warmup", 1, 0, 'w'},  {"out", 1, 0, 'o'},         {"print-dets", 0, 0, 'P'},
                            {"help", 0, 0, 'h'},    {0, 0, 0, 0}};
    for (int c; (c = getopt_long(argc, argv, "", opts, nullptr)) != -1;) {
        switch (c) {
            case 'e': engine_path = optarg; break;
            case 'f': frame_path = optarg; break;
            case 'p': preproc = optarg; break;
            case 'c': cpus_s = optarg; break;
            case 'r': rate = atof(optarg); break;
            case 'D': deadline_ms = atof(optarg); break;
            case 'd': duration = atof(optarg); break;
            case 'b': nbuf = atoi(optarg); break;
            case 'C': conf = (float)atof(optarg); break;
            case 'w': warmup = atol(optarg); break;
            case 'o': out = optarg; break;
            case 'P': print_dets = 1; break;
            default: usage();
        }
    }
    if (engine_path.empty() || frame_path.empty() || (preproc != "vic" && preproc != "cpu") || nbuf < 1) usage();
    const bool use_vic = preproc == "vic";
    std::vector<int> cpus;
    {
        cpu_set_t set;
        if (mcs_parse_cpus(cpus_s.c_str(), &set) < 1) usage();
        for (int i = 0, c; (c = mcs_nth_cpu(&set, i)) >= 0; i++) cpus.push_back(c);
    }
    mcs_pin_thread(cpus[0]);
    mcs_install_signals();

    // --- the fixed input frame
    std::vector<uint8_t> nv12((size_t)SRC_W * SRC_H * 3 / 2);
    {
        std::ifstream f(frame_path, std::ios::binary);
        if (!f.read((char *)nv12.data(), nv12.size())) { fprintf(stderr, "camera: cannot read %s (NV12 1920x1080)\n", frame_path.c_str()); return 1; }
    }

    // --- capture ring (NV12 surfaces for the VIC path, pinned host buffers for the CPU path)
    NvBufSurface *cap = nullptr, *lb = nullptr;
    std::vector<uint8_t *> cap_host(nbuf);
    if (use_vic) {
        NvBufSurfaceCreateParams cp = {};
        cp.width = SRC_W; cp.height = SRC_H; cp.colorFormat = NVBUF_COLOR_FORMAT_NV12;
        cp.layout = NVBUF_LAYOUT_PITCH; cp.memType = NVBUF_MEM_SURFACE_ARRAY;
        NB(NvBufSurfaceCreate(&cap, nbuf, &cp));
        cap->numFilled = nbuf;
        for (int b = 0; b < nbuf; b++) {
            NB(NvBufSurfaceMap(cap, b, -1, NVBUF_MAP_WRITE));
            NvBufSurfaceParams &sp = cap->surfaceList[b];
            for (int pl = 0; pl < 2; pl++) {
                const uint8_t *src = nv12.data() + (pl ? (size_t)SRC_W * SRC_H : 0);
                uint8_t *dst = (uint8_t *)sp.mappedAddr.addr[pl];
                for (uint32_t y = 0; y < sp.planeParams.height[pl]; y++)
                    memcpy(dst + (size_t)y * sp.planeParams.pitch[pl], src + (size_t)y * SRC_W, SRC_W);
            }
            NB(NvBufSurfaceSyncForDevice(cap, b, -1));
            NB(NvBufSurfaceUnMap(cap, b, -1));
        }
        cp.width = NET; cp.height = NET; cp.colorFormat = NVBUF_COLOR_FORMAT_RGBA;
        NB(NvBufSurfaceCreate(&lb, 1, &cp));
        lb->numFilled = 1;
        NB(NvBufSurfaceMemSet(lb, 0, -1, 114));  // grey letterbox bars; VIC writes only the content
        NvBufSurfTransformConfigParams cfg = {};
        cfg.compute_mode = NvBufSurfTransformCompute_VIC;
        cfg.gpu_id = 0;
        NB(NvBufSurfTransformSetSessionParams(&cfg));
        NB(NvBufSurfaceMapEglImage(lb, 0));  // CUDA reads the VIC output through EGL interop (below)
    } else {
        for (int b = 0; b < nbuf; b++) {
            CK(cudaHostAlloc(&cap_host[b], nv12.size(), cudaHostAllocDefault));
            memcpy(cap_host[b], nv12.data(), nv12.size());
        }
    }
    const uint8_t *lb_dev;
    int lb_pitch;
    uint8_t *lb_host = nullptr;
    if (use_vic) {
        // Register the surface's EGLImage with CUDA once; the mapped frame is a pitched device pointer to
        // the same memory VIC writes, so there is no copy. (NvBufSurfaceMapCudaBuffer is OpenRM-only.)
        CK(cudaFree(nullptr));  // create the primary context before using the driver API
        CUgraphicsResource res;
        CUeglFrame frame;
        if (cuGraphicsEGLRegisterImage(&res, lb->surfaceList[0].mappedAddr.eglImage,
                                       CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE) != CUDA_SUCCESS ||
            cuGraphicsResourceGetMappedEglFrame(&frame, res, 0, 0) != CUDA_SUCCESS ||
            frame.frameType != CU_EGL_FRAME_TYPE_PITCH) {
            fprintf(stderr, "camera: EGL interop failed for the VIC output surface\n");
            return 1;
        }
        lb_dev = (const uint8_t *)frame.frame.pPitch[0];
        lb_pitch = (int)frame.pitch;
    } else {
        lb_pitch = NET * 4;
        CK(cudaHostAlloc(&lb_host, (size_t)NET * NET * 4, cudaHostAllocMapped));
        memset(lb_host, 114, (size_t)NET * NET * 4);
        uint8_t *d;
        CK(cudaHostGetDevicePointer((void **)&d, lb_host, 0));
        lb_dev = d;
    }
    CpuPool pool;
    if (!use_vic) pool.start(cpus);

    // --- TensorRT engine
    Logger logger;
    std::vector<char> blob;
    {
        std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
        if (!f) { fprintf(stderr, "camera: cannot read engine %s\n", engine_path.c_str()); return 1; }
        blob.resize(f.tellg());
        f.seekg(0);
        f.read(blob.data(), blob.size());
    }
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine) { fprintf(stderr, "camera: engine deserialization failed\n"); return 1; }
    std::unique_ptr<nvinfer1::IExecutionContext> ctx(engine->createExecutionContext());
    const char *in_name = engine->getIOTensorName(0), *out_name = engine->getIOTensorName(1);
    nvinfer1::Dims od = engine->getTensorShape(out_name);  // [1, 4 + C, A]
    const int C = (int)od.d[1] - 4, A = (int)od.d[2];
    float *d_in, *d_out;
    CK(cudaMalloc(&d_in, (size_t)3 * NET * NET * sizeof(float)));
    CK(cudaMalloc(&d_out, (size_t)(4 + C) * A * sizeof(float)));
    ctx->setTensorAddress(in_name, d_in);
    ctx->setTensorAddress(out_name, d_out);
    const int MAX_DETS = 4096;
    Det *h_dets, *d_dets;
    int *h_count, *d_count;
    CK(cudaHostAlloc(&h_dets, MAX_DETS * sizeof(Det), cudaHostAllocMapped));
    CK(cudaHostAlloc(&h_count, sizeof(int), cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void **)&d_dets, h_dets, 0));
    CK(cudaHostGetDevicePointer((void **)&d_count, h_count, 0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::vector<Det> keep;
    keep.reserve(MAX_DETS);

    // --- transform params (VIC): whole source into the letterbox content rect
    NvBufSurfTransformRect src_rect = {0, 0, (uint32_t)SRC_W, (uint32_t)SRC_H};
    NvBufSurfTransformRect dst_rect = {(uint32_t)LB_TOP, 0, (uint32_t)NET, (uint32_t)LB_H};
    NvBufSurfTransformParams tp = {};
    tp.transform_flag = NVBUFSURF_TRANSFORM_FILTER | NVBUFSURF_TRANSFORM_CROP_SRC | NVBUFSURF_TRANSFORM_CROP_DST;
    tp.transform_filter = NvBufSurfTransformInter_Bilinear;
    tp.src_rect = &src_rect;
    tp.dst_rect = &dst_rect;

    auto run_frame = [&](int b) {
        if (use_vic) {
            NvBufSurface one = *cap;  // a 1-surface view of buffer b
            one.batchSize = 1; one.numFilled = 1; one.surfaceList = &cap->surfaceList[b];
            NB(NvBufSurfTransform(&one, lb, &tp));
        } else {
            pool.Y = cap_host[b];
            pool.UV = cap_host[b] + (size_t)SRC_W * SRC_H;
            pool.src_pitch = SRC_W; pool.dst = lb_host; pool.dst_pitch = lb_pitch;
            pool.run();
        }
        dim3 blk(32, 8), grd((NET + 31) / 32, (NET + 7) / 8);
        normalize_kernel<<<grd, blk, 0, st>>>(lb_dev, lb_pitch, d_in);
        if (!ctx->enqueueV3(st)) { fprintf(stderr, "camera: enqueueV3 failed\n"); exit(1); }
        *h_count = 0;
        decode_kernel<<<(A + 255) / 256, 256, 0, st>>>(d_out, C, A, conf, d_dets, MAX_DETS, d_count);
        CK(cudaStreamSynchronize(st));
        return nms(h_dets, std::min(*h_count, MAX_DETS), 0.45f, keep);
    };

    // Warm-up outside the measured run (lazy init, autotuning caches), and a sanity check.
    int nd = 0;
    for (int i = 0; i < 5; i++) nd = run_frame(i % nbuf);
    fprintf(stderr, "camera: %s preprocessing, %s, %d classes x %d anchors, %d detections on the test frame\n",
            use_vic ? "VIC" : "CPU", engine_path.c_str(), C, A, nd);
    if (print_dets)
        for (auto &d : keep)
            fprintf(stderr, "  class %d score %.2f box (%.0f,%.0f)-(%.0f,%.0f) in 640x640\n", d.cls, d.score, d.x1, d.y1, d.x2, d.y2);

    mcs_log_t log;
    size_t capn = (size_t)(rate * (duration > 0 ? duration : 3600) * 1.05) + 64;
    if (mcs_log_init(&log, "camera", capn)) return 1;
    uint64_t period = (uint64_t)(1e9 / rate), rel_deadline = deadline_ms > 0 ? (uint64_t)(deadline_ms * 1e6) : period;
    mcs_periodic_t per;
    mcs_periodic_init(&per, period, rel_deadline, duration);
    uint64_t id, rel;
    long dets_total = 0, frames = 0;
    while ((rel = mcs_periodic_next(&per, &log, &id))) {
        uint64_t start = mcs_now_ns();
        dets_total += run_frame((int)(id % nbuf));
        uint64_t end = mcs_now_ns();
        mcs_log_add(&log, id, rel, start, end, rel + rel_deadline, 0);
        frames++;
    }
    pool.stop();
    if (frames) fprintf(stderr, "camera: %.1f detections per frame\n", (double)dets_total / frames);
    int rc = mcs_log_finish(&log, out, (size_t)warmup) ? 1 : 0;
    if (use_vic) {
        NvBufSurfaceUnMapEglImage(lb, 0);
        NvBufSurfaceDestroy(lb);
        NvBufSurfaceDestroy(cap);
    }
    return rc;
}
