// cpu_aggressor: rate-limited DRAM bandwidth aggressor (STREAM kernels), one thread per CPU.
//
// Each thread streams over its own arrays, far larger than every cache level, in chunks of
// --chunk-kb. Before each chunk it checks a per-thread token bucket refilled at --gbps / threads,
// and sleeps until the chunk fits, so the delivered rate tracks the setpoint from 0 up to what
// the memory system can give. --gbps 0 means unlimited: that run is the Phase 0 STREAM peak.
//
// Bytes are counted the STREAM way (triad 24 B per element: read b, read c, write a; copy 16 B;
// read 8 B). DRAM sees more for kernels that store, because a store miss first reads the line
// (write-allocate): triad moves ~32 B per element at the controller. The CSV reports the
// STREAM-convention number; cross-check against EMC utilization.
//
//   cpu_aggressor --cpus 0-2 --duration 10                       # peak
//   cpu_aggressor --cpus 0-2 --gbps 20 --duration 180 --out bw.csv
#define _GNU_SOURCE 1
#include <getopt.h>
#include <stdatomic.h>

#include "../common/jobs.h"

typedef enum { K_TRIAD, K_COPY, K_READ } kernel_t;

typedef struct {
    int cpu;
    double *a, *b, *c;
    size_t n;            // elements per array
    size_t chunk;        // elements per chunk
    double rate_bps;     // this thread's share; 0 = unlimited
    kernel_t kernel;
    _Atomic uint64_t bytes;  // delivered so far
    double sink;
} worker_t;

static uint64_t bytes_per_elem(kernel_t k) { return k == K_TRIAD ? 24 : k == K_COPY ? 16 : 8; }
static volatile int g_go = 0;

static void *worker(void *arg) {
    worker_t *w = (worker_t *)arg;
    if (w->cpu >= 0 && mcs_pin_thread(w->cpu)) perror("pin");
    size_t n = w->n;
    double *a = (double *)mmap(NULL, n * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    double *b = (double *)mmap(NULL, n * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    double *c = (double *)mmap(NULL, n * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (a == MAP_FAILED || b == MAP_FAILED || c == MAP_FAILED) { perror("mmap"); exit(1); }
    for (size_t i = 0; i < n; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.5; }  // first touch on this CPU's node
    w->a = a; w->b = b; w->c = c;
    while (!g_go) { }

    const uint64_t chunk_bytes = w->chunk * bytes_per_elem(w->kernel);
    const double s = 3.0;
    uint64_t t0 = mcs_now_ns(), done = 0;
    size_t pos = 0;
    double sum = 0;
    while (!mcs_stop) {
        if (w->rate_bps > 0) {
            // Allow one chunk of burst: wait until done + chunk <= rate * elapsed + chunk.
            uint64_t due = t0 + (uint64_t)((double)done / w->rate_bps * 1e9);
            if (mcs_now_ns() < due) mcs_sleep_until(due, 20000);
        }
        size_t end = pos + w->chunk;
        if (end > n) end = n;
        switch (w->kernel) {
            case K_TRIAD: for (size_t i = pos; i < end; i++) a[i] = b[i] + s * c[i]; break;
            case K_COPY: for (size_t i = pos; i < end; i++) a[i] = b[i]; break;
            case K_READ: for (size_t i = pos; i < end; i++) sum += b[i]; break;
        }
        uint64_t moved = (end - pos) * bytes_per_elem(w->kernel);
        done += moved;
        atomic_store_explicit(&w->bytes, done, memory_order_relaxed);
        pos = end == n ? 0 : end;
        (void)chunk_bytes;
    }
    w->sink = sum + a[n / 2];
    return NULL;
}

static void usage(void) {
    fprintf(stderr,
            "usage: cpu_aggressor --cpus 0-2 [--gbps G | --pct P --peak-gbps G] [--kernel triad|copy|read]\n"
            "                     [--mb-per-thread 768] [--chunk-kb 256] [--duration 10] [--out bw.csv]\n"
            "  --gbps 0 (default) = unlimited; that run measures the achievable peak.\n");
    exit(2);
}

int main(int argc, char **argv) {
    const char *cpus = NULL, *out = NULL, *kname = "triad";
    double gbps = 0, pct = -1, peak = 0, duration = 10, mb = 768, chunk_kb = 256;
    static struct option opts[] = {{"cpus", 1, 0, 'c'},     {"gbps", 1, 0, 'g'},   {"pct", 1, 0, 'P'},
                                   {"peak-gbps", 1, 0, 'k'}, {"kernel", 1, 0, 'K'}, {"mb-per-thread", 1, 0, 'm'},
                                   {"chunk-kb", 1, 0, 'C'}, {"duration", 1, 0, 'd'}, {"out", 1, 0, 'o'},
                                   {"help", 0, 0, 'h'},     {0, 0, 0, 0}};
    for (int ch; (ch = getopt_long(argc, argv, "", opts, NULL)) != -1;) {
        switch (ch) {
            case 'c': cpus = optarg; break;
            case 'g': gbps = atof(optarg); break;
            case 'P': pct = atof(optarg); break;
            case 'k': peak = atof(optarg); break;
            case 'K': kname = optarg; break;
            case 'm': mb = atof(optarg); break;
            case 'C': chunk_kb = atof(optarg); break;
            case 'd': duration = atof(optarg); break;
            case 'o': out = optarg; break;
            default: usage();
        }
    }
    if (!cpus) usage();
    if (pct >= 0) {
        if (peak <= 0) { fprintf(stderr, "--pct needs --peak-gbps\n"); usage(); }
        gbps = peak * pct / 100.0;
        if (pct == 0) { fprintf(stderr, "cpu_aggressor: 0%% intensity, idling\n"); }
    }
    kernel_t kernel = !strcmp(kname, "triad") ? K_TRIAD : !strcmp(kname, "copy") ? K_COPY
                    : !strcmp(kname, "read") ? K_READ : (usage(), K_TRIAD);
    cpu_set_t set;
    int nt = mcs_parse_cpus(cpus, &set);
    if (nt < 1) usage();
    mcs_install_signals();

    if (pct == 0) {  // a 0% level still runs as a process so the harness is uniform
        uint64_t end = mcs_now_ns() + (uint64_t)(duration * 1e9);
        while (!mcs_stop && mcs_now_ns() < end) mcs_sleep_until(mcs_now_ns() + 100000000ull, 0);
        return 0;
    }

    worker_t *w = (worker_t *)calloc(nt, sizeof(worker_t));
    pthread_t *th = (pthread_t *)calloc(nt, sizeof(pthread_t));
    size_t n = (size_t)(mb / 3 * 1024 * 1024 / 8);
    for (int i = 0; i < nt; i++) {
        w[i].cpu = mcs_nth_cpu(&set, i);
        w[i].n = n;
        w[i].chunk = (size_t)(chunk_kb * 1024 / bytes_per_elem(kernel));
        w[i].rate_bps = gbps > 0 ? gbps * 1e9 / nt : 0;
        w[i].kernel = kernel;
        pthread_create(&th[i], NULL, worker, &w[i]);
    }
    // Wait for every thread to finish first touch, then start together.
    for (int i = 0; i < nt; i++)
        while (!__atomic_load_n(&w[i].a, __ATOMIC_ACQUIRE)) mcs_sleep_until(mcs_now_ns() + 1000000, 0);
    fprintf(stderr, "cpu_aggressor: %s on %d thread(s) (%s), %.0f MB per thread, target %s\n", kname, nt, cpus, mb,
            gbps > 0 ? "rate-limited" : "unlimited (peak)");
    if (gbps > 0) fprintf(stderr, "cpu_aggressor: target %.2f GB/s\n", gbps);

    FILE *f = out ? fopen(out, "w") : NULL;
    if (out && !f) { perror(out); return 1; }
    if (f) fprintf(f, "t_ns,interval_s,bytes,gbps,target_gbps\n");
    g_go = 1;
    uint64_t t0 = mcs_now_ns(), last_t = t0, last_b = 0, end = t0 + (uint64_t)(duration * 1e9);
    double sum_gbps = 0;
    int samples = 0;
    while (!mcs_stop) {
        uint64_t next = last_t + 1000000000ull;
        if (duration > 0 && next > end) next = end;
        mcs_sleep_until(next, 0);
        uint64_t now = mcs_now_ns(), b = 0;
        for (int i = 0; i < nt; i++) b += atomic_load_explicit(&w[i].bytes, memory_order_relaxed);
        double dt = (now - last_t) / 1e9, g = (b - last_b) / dt / 1e9;
        if (f) fprintf(f, "%llu,%.6f,%llu,%.3f,%.3f\n", (unsigned long long)now, dt,
                       (unsigned long long)(b - last_b), g, gbps);
        if (now - t0 > 1000000000ull) { sum_gbps += g; samples++; }  // skip the first second
        last_t = now; last_b = b;
        if (duration > 0 && now >= end) break;
    }
    mcs_stop = 1;
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    if (f) fclose(f);
    fprintf(stderr, "cpu_aggressor: delivered %.2f GB/s mean (STREAM convention, first second excluded)\n",
            samples ? sum_gbps / samples : 0);
    return 0;
}
