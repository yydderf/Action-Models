// gpu_aggressor: rate-limited GPU DRAM bandwidth aggressor, and the GPU compute hog.
//
//   --mode bw (default): a vectorized copy kernel streams between two --mb buffers in launches of
//     --chunk-mb. Launches are paced by a token bucket so delivered bandwidth (read + write bytes)
//     tracks --gbps; --gbps 0 is unlimited, which is the Phase 0 GPU copy peak.
//   --mode compute: the negative control. A register-resident FMA loop on every SM, launched
//     back to back: high SM utilization, almost no DRAM traffic.
//
// Writes one CSV line per second (delivered GB/s, or GFLOP/s for compute).
//
//   gpu_aggressor --duration 10                       # bandwidth peak
//   gpu_aggressor --gbps 40 --duration 180 --out bw.csv
//   gpu_aggressor --mode compute --duration 180
#include <cuda_runtime.h>
#include <getopt.h>

#include "../common/jobs.h"

#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            fprintf(stderr, "gpu_aggressor: %s: %s\n", #x, cudaGetErrorString(e_));           \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

__global__ void copy_kernel(const float4 *__restrict__ src, float4 *__restrict__ dst, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        dst[i] = src[i];
}

// 8 independent FMA chains per thread keep the pipes full; the result is written once so the
// compiler cannot drop the loop. Memory traffic: one store per thread per launch.
__global__ void fma_kernel(float *out, int iters, float a, float b) {
    float x0 = threadIdx.x, x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3, x4 = x0 + 4, x5 = x0 + 5, x6 = x0 + 6, x7 = x0 + 7;
    for (int i = 0; i < iters; i++) {
        x0 = fmaf(x0, a, b); x1 = fmaf(x1, a, b); x2 = fmaf(x2, a, b); x3 = fmaf(x3, a, b);
        x4 = fmaf(x4, a, b); x5 = fmaf(x5, a, b); x6 = fmaf(x6, a, b); x7 = fmaf(x7, a, b);
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}

static void usage() {
    fprintf(stderr,
            "usage: gpu_aggressor [--mode bw|compute] [--gbps G | --pct P --peak-gbps G] [--mb 1024]\n"
            "                     [--chunk-mb 16] [--duration 10] [--cpus 2] [--out bw.csv]\n"
            "  --gbps 0 (default) = unlimited; that run measures the achievable GPU copy peak.\n");
    exit(2);
}

int main(int argc, char **argv) {
    const char *mode = "bw", *out = nullptr, *cpus = nullptr;
    double gbps = 0, pct = -1, peak = 0, mb = 1024, chunk_mb = 16, duration = 10;
    static option opts[] = {{"mode", 1, 0, 'M'}, {"gbps", 1, 0, 'g'},     {"pct", 1, 0, 'P'},     {"peak-gbps", 1, 0, 'k'},
                            {"mb", 1, 0, 'm'},   {"chunk-mb", 1, 0, 'C'}, {"duration", 1, 0, 'd'}, {"cpus", 1, 0, 'c'},
                            {"out", 1, 0, 'o'},  {"help", 0, 0, 'h'},     {0, 0, 0, 0}};
    for (int c; (c = getopt_long(argc, argv, "", opts, nullptr)) != -1;) {
        switch (c) {
            case 'M': mode = optarg; break;
            case 'g': gbps = atof(optarg); break;
            case 'P': pct = atof(optarg); break;
            case 'k': peak = atof(optarg); break;
            case 'm': mb = atof(optarg); break;
            case 'C': chunk_mb = atof(optarg); break;
            case 'd': duration = atof(optarg); break;
            case 'c': cpus = optarg; break;
            case 'o': out = optarg; break;
            default: usage();
        }
    }
    bool compute = !strcmp(mode, "compute");
    if (!compute && strcmp(mode, "bw")) usage();
    if (pct >= 0) {
        if (peak <= 0) { fprintf(stderr, "--pct needs --peak-gbps\n"); usage(); }
        gbps = peak * pct / 100.0;
    }
    if (cpus) {
        cpu_set_t set;
        if (mcs_parse_cpus(cpus, &set) < 1) usage();
        mcs_pin_thread(mcs_nth_cpu(&set, 0));
    }
    mcs_install_signals();

    if (pct == 0) {  // 0% level: idle process, so the harness is uniform
        fprintf(stderr, "gpu_aggressor: 0%% intensity, idling\n");
        uint64_t end = mcs_now_ns() + (uint64_t)(duration * 1e9);
        while (!mcs_stop && mcs_now_ns() < end) mcs_sleep_until(mcs_now_ns() + 100000000ull, 0);
        return 0;
    }

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    FILE *f = out ? fopen(out, "w") : nullptr;
    if (out && !f) { perror(out); return 1; }
    if (f) fprintf(f, compute ? "t_ns,interval_s,launches,gflops\n" : "t_ns,interval_s,bytes,gbps,target_gbps\n");

    uint64_t t0 = mcs_now_ns(), end = duration > 0 ? t0 + (uint64_t)(duration * 1e9) : UINT64_MAX;
    uint64_t last_t = t0;
    double sum = 0;
    int samples = 0;

    if (compute) {
        const int threads = 256, blocks = prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / threads);
        const int iters = 1 << 16;  // ~ a few ms per launch on Orin
        float *d_out;
        CK(cudaMalloc(&d_out, (size_t)blocks * threads * sizeof(float)));
        const double flop_per_launch = 2.0 * 8 * iters * (double)blocks * threads;
        fprintf(stderr, "gpu_aggressor: compute hog on %s (%d SMs), %d blocks x %d threads\n", prop.name,
                prop.multiProcessorCount, blocks, threads);
        uint64_t launches = 0, last_l = 0;
        while (!mcs_stop && mcs_now_ns() < end) {
            fma_kernel<<<blocks, threads, 0, st>>>(d_out, iters, 0.999f, 0.001f);
            CK(cudaStreamSynchronize(st));
            launches++;
            uint64_t now = mcs_now_ns();
            if (now - last_t >= 1000000000ull) {
                double dt = (now - last_t) / 1e9, g = (launches - last_l) * flop_per_launch / dt / 1e9;
                if (f) fprintf(f, "%llu,%.6f,%llu,%.1f\n", (unsigned long long)now, dt,
                               (unsigned long long)(launches - last_l), g);
                if (now - t0 > 1000000000ull) { sum += g; samples++; }
                last_t = now; last_l = launches;
            }
        }
        fprintf(stderr, "gpu_aggressor: %.0f GFLOP/s mean (FP32 FMA)\n", samples ? sum / samples : 0);
    } else {
        size_t n = (size_t)(mb * 1048576) / sizeof(float4), chunk = (size_t)(chunk_mb * 1048576) / sizeof(float4);
        if (chunk > n) chunk = n;
        float4 *a, *b;
        CK(cudaMalloc(&a, n * sizeof(float4)));
        CK(cudaMalloc(&b, n * sizeof(float4)));
        CK(cudaMemset(a, 0, n * sizeof(float4)));
        CK(cudaMemset(b, 0, n * sizeof(float4)));
        const int threads = 256, blocks = prop.multiProcessorCount * 8;
        const uint64_t bytes_per_launch = 2ull * chunk * sizeof(float4);  // read + write
        const double rate = gbps * 1e9;
        // Unlimited: keep several launches queued between syncs. Limited: sync each launch so the
        // bucket sees completed bytes, and wait for tokens before the next one.
        const int batch = rate > 0 ? 1 : 8;
        fprintf(stderr, "gpu_aggressor: copy on %s, 2 x %.0f MB buffers, %.0f MB per launch, target %s\n",
                prop.name, mb, chunk_mb * 2, rate > 0 ? "rate-limited" : "unlimited (peak)");
        if (rate > 0) fprintf(stderr, "gpu_aggressor: target %.2f GB/s\n", gbps);
        uint64_t done = 0, last_b = 0;
        size_t pos = 0;
        uint64_t start = mcs_now_ns();
        while (!mcs_stop && mcs_now_ns() < end) {
            if (rate > 0) {
                uint64_t due = start + (uint64_t)((double)done / rate * 1e9);
                if (mcs_now_ns() < due) mcs_sleep_until(due, 20000);
            }
            for (int k = 0; k < batch; k++) {
                size_t len = pos + chunk <= n ? chunk : n - pos;
                if (pos & 1) copy_kernel<<<blocks, threads, 0, st>>>(b + pos, a + pos, len);
                else copy_kernel<<<blocks, threads, 0, st>>>(a + pos, b + pos, len);
                pos = pos + chunk >= n ? 0 : pos + chunk;
                done += 2ull * len * sizeof(float4);
            }
            CK(cudaStreamSynchronize(st));
            uint64_t now = mcs_now_ns();
            if (now - last_t >= 1000000000ull) {
                double dt = (now - last_t) / 1e9, g = (done - last_b) / dt / 1e9;
                if (f) fprintf(f, "%llu,%.6f,%llu,%.3f,%.3f\n", (unsigned long long)now, dt,
                               (unsigned long long)(done - last_b), g, gbps);
                if (now - t0 > 1000000000ull) { sum += g; samples++; }
                last_t = now; last_b = done;
            }
        }
        (void)bytes_per_launch;
        fprintf(stderr, "gpu_aggressor: delivered %.2f GB/s mean (read + write, first second excluded)\n",
                samples ? sum / samples : 0);
    }
    if (f) fclose(f);
    return 0;
}
