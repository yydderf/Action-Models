// jobs.h: per-job timing records shared by every workload in the memory contention study.
//
// One record per job: release, start, end and absolute deadline, all CLOCK_MONOTONIC ns, the
// same clock as perf (-k CLOCK_MONOTONIC), Nsight Systems and the replay client. Records go into
// a preallocated, pre-faulted, mlock'ed array and are written to CSV only at exit, so logging
// adds no allocation, page faults or I/O during a run.
//
// CSV columns (matching the plan's `jobs` table; run_id and condition are added by the harness):
//   workload,job_id,t_release,t_start,t_end,deadline,missed,dropped
// A dropped job is a release that was skipped because the previous job overran past it (the
// sensor's 1-deep queue was overwritten); it has t_start = t_end = 0 and counts as a miss.
//
// Header-only, C and C++.
#ifndef MCS_JOBS_H
#define MCS_JOBS_H

#define _GNU_SOURCE 1
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline uint64_t mcs_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

// Sleep until an absolute CLOCK_MONOTONIC time. Sleeps to within spin_ns, then spins, so short
// periods (1 kHz control) release on time without depending on timer slack.
static inline void mcs_sleep_until(uint64_t t_ns, uint64_t spin_ns) {
    for (;;) {
        uint64_t now = mcs_now_ns();
        if (now >= t_ns) return;
        if (t_ns - now <= spin_ns) {
            while (mcs_now_ns() < t_ns) { }
            return;
        }
        uint64_t target = t_ns - spin_ns;
        struct timespec ts = {(time_t)(target / 1000000000ull), (long)(target % 1000000000ull)};
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
    }
}

// ----------------------------------------------------------------------------------- stop flag

static volatile sig_atomic_t mcs_stop = 0;
static void mcs_on_signal(int sig) { (void)sig; mcs_stop = 1; }
static inline void mcs_install_signals(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = mcs_on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
}

// ----------------------------------------------------------------------------------- cpus

// Parse "4", "5-6", "8,10-11" into a cpu_set_t. Returns the number of CPUs, or -1 on error.
static inline int mcs_parse_cpus(const char *spec, cpu_set_t *set) {
    CPU_ZERO(set);
    int n = 0;
    const char *p = spec;
    while (*p) {
        char *end;
        long a = strtol(p, &end, 10);
        if (end == p || a < 0) return -1;
        long b = a;
        if (*end == '-') {
            p = end + 1;
            b = strtol(p, &end, 10);
            if (end == p || b < a) return -1;
        }
        for (long c = a; c <= b; c++) { CPU_SET((int)c, set); n++; }
        p = end;
        if (*p == ',') p++;
        else if (*p) return -1;
    }
    return n;
}

// The i-th CPU in a set, for pinning one thread per CPU.
static inline int mcs_nth_cpu(const cpu_set_t *set, int i) {
    for (int c = 0; c < CPU_SETSIZE; c++)
        if (CPU_ISSET(c, set) && i-- == 0) return c;
    return -1;
}

static inline int mcs_pin_thread(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    return pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}

// SCHED_FIFO at `prio` for the calling thread (needs CAP_SYS_NICE, i.e. sudo). prio 0 = leave as is.
static inline void mcs_set_fifo(int prio) {
    if (prio <= 0) return;
    struct sched_param sp = {.sched_priority = prio};
    int rc = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    if (rc) fprintf(stderr, "warning: SCHED_FIFO %d: %s (run with sudo)\n", prio, strerror(rc));
}

// ----------------------------------------------------------------------------------- job log

typedef struct {
    uint64_t id, release, start, end, deadline;
    uint8_t dropped;
} mcs_job_t;

typedef struct {
    const char *workload;
    mcs_job_t *recs;
    size_t cap, n;
    uint64_t overflow;  // records that did not fit; the run should be longer-capacity
} mcs_log_t;

static inline int mcs_log_init(mcs_log_t *log, const char *workload, size_t cap) {
    log->workload = workload;
    log->cap = cap;
    log->n = 0;
    log->overflow = 0;
    size_t bytes = cap * sizeof(mcs_job_t);
    log->recs = (mcs_job_t *)mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (log->recs == MAP_FAILED) { perror("mmap job log"); return -1; }
    if (mlock(log->recs, bytes) != 0) {
        // Not fatal: MAP_POPULATE already faulted the pages in. mlock needs RLIMIT_MEMLOCK.
        memset(log->recs, 0, bytes);
    }
    return 0;
}

static inline void mcs_log_add(mcs_log_t *log, uint64_t id, uint64_t release, uint64_t start,
                               uint64_t end, uint64_t deadline, int dropped) {
    if (log->n >= log->cap) { log->overflow++; return; }
    mcs_job_t *r = &log->recs[log->n++];
    r->id = id; r->release = release; r->start = start; r->end = end;
    r->deadline = deadline; r->dropped = (uint8_t)dropped;
}

static int mcs_cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

// Print a one-line summary (response time = end - release) and write the CSV if path != NULL.
// `skip` leading records (warm-up) are excluded from the summary but kept in the CSV.
static inline int mcs_log_finish(mcs_log_t *log, const char *path, size_t skip) {
    size_t n = log->n, done = 0, missed = 0, dropped = 0;
    uint64_t *rt = (uint64_t *)malloc((n ? n : 1) * sizeof(uint64_t));
    for (size_t i = skip; i < n; i++) {
        mcs_job_t *r = &log->recs[i];
        if (r->dropped) { dropped++; missed++; continue; }
        rt[done++] = r->end - r->release;
        if (r->end > r->deadline) missed++;
    }
    qsort(rt, done, sizeof(uint64_t), mcs_cmp_u64);
#define MCS_PCT(p) (done ? rt[(size_t)((p) / 100.0 * (done - 1) + 0.5)] / 1e6 : 0.0)
    fprintf(stderr,
            "%s: %zu jobs (%zu warm-up excluded), response ms p50 %.3f p99 %.3f p99.9 %.3f max %.3f, "
            "missed %zu (%.3f%%), dropped %zu%s\n",
            log->workload, n - (skip < n ? skip : n), skip < n ? skip : n, MCS_PCT(50), MCS_PCT(99),
            MCS_PCT(99.9), done ? rt[done - 1] / 1e6 : 0.0, missed,
            (n > skip) ? 100.0 * missed / (n - skip) : 0.0, dropped,
            log->overflow ? " [log full: increase capacity]" : "");
#undef MCS_PCT
    free(rt);
    if (!path) return 0;
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return -1; }
    fprintf(f, "workload,job_id,t_release,t_start,t_end,deadline,missed,dropped\n");
    for (size_t i = 0; i < n; i++) {
        mcs_job_t *r = &log->recs[i];
        int miss = r->dropped || r->end > r->deadline;
        fprintf(f, "%s,%llu,%llu,%llu,%llu,%llu,%d,%d\n", log->workload, (unsigned long long)r->id,
                (unsigned long long)r->release, (unsigned long long)r->start,
                (unsigned long long)r->end, (unsigned long long)r->deadline, miss, r->dropped);
    }
    fclose(f);
    fprintf(stderr, "%s: wrote %s\n", log->workload, path);
    return 0;
}

// ----------------------------------------------------------------------------------- periodic

// Periodic release on a fixed grid with a 1-deep queue: when a job ends after one or more later
// releases, the intermediate releases are logged as dropped and the job runs for the newest one,
// as with a sensor that overwrites its buffer. Returns the next release to run, or 0 to stop.
typedef struct {
    uint64_t t0, period, rel_deadline, end_at, next_id;
    uint64_t spin_ns;
} mcs_periodic_t;

static inline void mcs_periodic_init(mcs_periodic_t *p, uint64_t period_ns, uint64_t rel_deadline_ns,
                                     double duration_s) {
    p->period = period_ns;
    p->rel_deadline = rel_deadline_ns;
    p->t0 = mcs_now_ns() + 10 * 1000000ull;  // first release 10 ms from now
    p->end_at = duration_s > 0 ? p->t0 + (uint64_t)(duration_s * 1e9) : UINT64_MAX;
    p->next_id = 0;
    p->spin_ns = period_ns <= 2000000ull ? 100000ull : 50000ull;
}

// Wait for the next release. Logs dropped releases. Returns release time, or 0 when done.
static inline uint64_t mcs_periodic_next(mcs_periodic_t *p, mcs_log_t *log, uint64_t *id_out) {
    uint64_t rel = p->t0 + p->next_id * p->period;
    uint64_t now = mcs_now_ns();
    if (now > rel + p->period) {  // overran past at least one later release
        uint64_t newest = (now - p->t0) / p->period;
        for (uint64_t k = p->next_id; k < newest; k++) {
            uint64_t r = p->t0 + k * p->period;
            mcs_log_add(log, k, r, 0, 0, r + p->rel_deadline, 1);
        }
        p->next_id = newest;
        rel = p->t0 + p->next_id * p->period;
    }
    if (rel >= p->end_at || mcs_stop) return 0;
    mcs_sleep_until(rel, p->spin_ns);
    *id_out = p->next_id++;
    return rel;
}

#ifdef __cplusplus
}
#endif
#endif
