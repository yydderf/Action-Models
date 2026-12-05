// control_loop: 1 kHz manipulator control loop, a CPU victim for the memory contention study.
//
// Each job is one control cycle for a 7-DoF Franka Panda tracking a circular end-effector path:
//   1. forward kinematics and the geometric Jacobian at the current joint state
//   2. one damped-least-squares IK step toward the target pose (6x6 Cholesky solve)
//   3. a collision check: the arm is rolled forward --lookahead steps along that velocity, and
//      --points points per link are looked up (trilinear) in a Euclidean distance field (ESDF)
//      of --grid-mb; the step is scaled down near obstacles, as a safety filter would
//   4. a 256-byte telemetry record appended to a 4 MB ring buffer
// Steps 1-2 are cache-resident; the ESDF lookups and the telemetry stream are what reach DRAM.
// A small --grid-mb (e.g. 0.25) makes the whole loop cache-resident for the Phase 4 control.
//
//   control_loop --cpus 4 --duration 180 --out jobs.csv
#define _GNU_SOURCE 1
#include <getopt.h>
#include <math.h>

#include "../common/jobs.h"

#define NJ 7

typedef struct { double m[4][4]; } mat4;

static const double DH_A[NJ] = {0, 0, 0, 0.0825, -0.0825, 0, 0.088};
static const double DH_D[NJ] = {0.333, 0, 0.316, 0, 0.384, 0, 0};
static const double DH_ALPHA[NJ] = {0, -M_PI / 2, M_PI / 2, M_PI / 2, -M_PI / 2, M_PI / 2, M_PI / 2};
static const double FLANGE_D = 0.107 + 0.1034;  // flange + hand to the fingertip centre
static const double Q_MIN[NJ] = {-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973};
static const double Q_MAX[NJ] = {2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973};

static mat4 mat_mul(const mat4 *a, const mat4 *b) {
    mat4 r;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            double s = 0;
            for (int k = 0; k < 4; k++) s += a->m[i][k] * b->m[k][j];
            r.m[i][j] = s;
        }
    return r;
}

// Modified DH (Craig): RotX(alpha) TransX(a) RotZ(theta) TransZ(d).
static mat4 dh(double a, double d, double alpha, double theta) {
    double ca = cos(alpha), sa = sin(alpha), ct = cos(theta), st = sin(theta);
    mat4 t = {{{ct, -st, 0, a}, {st * ca, ct * ca, -sa, -d * sa}, {st * sa, ct * sa, ca, d * ca}, {0, 0, 0, 1}}};
    return t;
}

// Joint frames T[0..NJ-1] and the tool frame T[NJ].
static void fk(const double q[NJ], mat4 T[NJ + 1]) {
    mat4 acc = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};
    for (int i = 0; i < NJ; i++) {
        mat4 t = dh(DH_A[i], DH_D[i], DH_ALPHA[i], q[i]);
        acc = mat_mul(&acc, &t);
        T[i] = acc;
    }
    mat4 tool = dh(0, FLANGE_D, 0, -M_PI / 4);
    T[NJ] = mat_mul(&acc, &tool);
}

static void jacobian(const mat4 T[NJ + 1], double J[6][NJ]) {
    const double *pe = (const double[]){T[NJ].m[0][3], T[NJ].m[1][3], T[NJ].m[2][3]};
    for (int i = 0; i < NJ; i++) {
        double z[3] = {T[i].m[0][2], T[i].m[1][2], T[i].m[2][2]};
        double d[3] = {pe[0] - T[i].m[0][3], pe[1] - T[i].m[1][3], pe[2] - T[i].m[2][3]};
        J[0][i] = z[1] * d[2] - z[2] * d[1];
        J[1][i] = z[2] * d[0] - z[0] * d[2];
        J[2][i] = z[0] * d[1] - z[1] * d[0];
        J[3][i] = z[0]; J[4][i] = z[1]; J[5][i] = z[2];
    }
}

// Solve (A) x = b for symmetric positive definite 6x6 A, in place (Cholesky).
static int chol_solve6(double A[6][6], double b[6]) {
    for (int j = 0; j < 6; j++) {
        double s = A[j][j];
        for (int k = 0; k < j; k++) s -= A[j][k] * A[j][k];
        if (s <= 0) return -1;
        A[j][j] = sqrt(s);
        for (int i = j + 1; i < 6; i++) {
            double t = A[i][j];
            for (int k = 0; k < j; k++) t -= A[i][k] * A[j][k];
            A[i][j] = t / A[j][j];
        }
    }
    for (int i = 0; i < 6; i++) {
        double t = b[i];
        for (int k = 0; k < i; k++) t -= A[i][k] * b[k];
        b[i] = t / A[i][i];
    }
    for (int i = 5; i >= 0; i--) {
        double t = b[i];
        for (int k = i + 1; k < 6; k++) t -= A[k][i] * b[k];
        b[i] = t / A[i][i];
    }
    return 0;
}

// ----------------------------------------------------------------------------------- ESDF

typedef struct {
    float *d;
    int n;          // cells per side
    double res;     // m per cell
    double org[3];  // world position of cell (0,0,0)
} esdf_t;

// Distance field of a workspace with a table, a shelf and a few objects, computed analytically.
static double scene_distance(double x, double y, double z) {
    double d = z + 0.02;  // table top just below the base plane
    // shelf: a box in front of the robot
    double bx = fabs(x - 0.65) - 0.15, by = fabs(y) - 0.40, bz = fabs(z - 0.55) - 0.02;
    double ox = fmax(bx, 0), oy = fmax(by, 0), oz = fmax(bz, 0);
    double box = sqrt(ox * ox + oy * oy + oz * oz) + fmin(fmax(bx, fmax(by, bz)), 0);
    d = fmin(d, box);
    // objects on the table: spheres
    static const double S[4][4] = {{0.5, 0.25, 0.05, 0.05}, {0.45, -0.3, 0.06, 0.06},
                                   {0.35, 0.05, 0.04, 0.04}, {0.6, -0.1, 0.08, 0.08}};
    for (int i = 0; i < 4; i++) {
        double dx = x - S[i][0], dy = y - S[i][1], dz = z - S[i][2];
        d = fmin(d, sqrt(dx * dx + dy * dy + dz * dz) - S[i][3]);
    }
    return d;
}

static int esdf_init(esdf_t *g, double grid_mb) {
    size_t cells = (size_t)(grid_mb * 1024 * 1024 / sizeof(float));
    g->n = (int)cbrt((double)cells);
    if (g->n < 8) g->n = 8;
    g->res = 1.6 / g->n;  // 1.6 m cube around the arm's reach
    g->org[0] = -0.8; g->org[1] = -0.8; g->org[2] = -0.2;
    size_t bytes = (size_t)g->n * g->n * g->n * sizeof(float);
    g->d = (float *)mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (g->d == MAP_FAILED) return -1;
    for (int k = 0; k < g->n; k++)
        for (int j = 0; j < g->n; j++)
            for (int i = 0; i < g->n; i++)
                g->d[((size_t)k * g->n + j) * g->n + i] =
                    (float)scene_distance(g->org[0] + i * g->res, g->org[1] + j * g->res, g->org[2] + k * g->res);
    return 0;
}

static float esdf_lookup(const esdf_t *g, double x, double y, double z) {
    double fx = (x - g->org[0]) / g->res, fy = (y - g->org[1]) / g->res, fz = (z - g->org[2]) / g->res;
    int n = g->n;
    if (fx < 0 || fy < 0 || fz < 0 || fx >= n - 1 || fy >= n - 1 || fz >= n - 1) return 1.0f;
    int i = (int)fx, j = (int)fy, k = (int)fz;
    double tx = fx - i, ty = fy - j, tz = fz - k;
    const float *c = g->d + ((size_t)k * n + j) * n + i;
    size_t sy = (size_t)n, sz = (size_t)n * n;
    double c00 = c[0] * (1 - tx) + c[1] * tx, c10 = c[sy] * (1 - tx) + c[sy + 1] * tx;
    double c01 = c[sz] * (1 - tx) + c[sz + 1] * tx, c11 = c[sz + sy] * (1 - tx) + c[sz + sy + 1] * tx;
    double c0 = c00 * (1 - ty) + c10 * ty, c1 = c01 * (1 - ty) + c11 * ty;
    return (float)(c0 * (1 - tz) + c1 * tz);
}

// Minimum clearance of the arm at joint state q, sampling `pts` points on each link.
static double arm_clearance(const esdf_t *g, const double q[NJ], int pts) {
    mat4 T[NJ + 1];
    fk(q, T);
    double best = 1e9;
    double prev[3] = {0, 0, 0.333 * 0.5};
    for (int l = 1; l <= NJ; l++) {
        double cur[3] = {T[l].m[0][3], T[l].m[1][3], T[l].m[2][3]};
        for (int s = 1; s <= pts; s++) {
            double t = (double)s / pts;
            double d = esdf_lookup(g, prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1]),
                                   prev[2] + t * (cur[2] - prev[2]));
            if (d < best) best = d;
        }
        memcpy(prev, cur, sizeof prev);
    }
    return best;
}

// ----------------------------------------------------------------------------------- main

static void usage(void) {
    fprintf(stderr,
            "usage: control_loop [--cpus 4] [--rate 1000] [--deadline-us 1000] [--duration 180]\n"
            "                    [--grid-mb 8] [--lookahead 10] [--points 4] [--warmup 1000]\n"
            "                    [--fifo PRIO] [--out jobs.csv]\n");
    exit(2);
}

int main(int argc, char **argv) {
    const char *cpus = NULL, *out = NULL;
    double rate = 1000, deadline_us = 0, duration = 10, grid_mb = 8;
    int lookahead = 10, points = 4, fifo = 0;
    long warmup = 1000;
    static struct option opts[] = {{"cpus", 1, 0, 'c'},     {"rate", 1, 0, 'r'},   {"deadline-us", 1, 0, 'D'},
                                   {"duration", 1, 0, 'd'}, {"grid-mb", 1, 0, 'g'}, {"lookahead", 1, 0, 'l'},
                                   {"points", 1, 0, 'p'},   {"fifo", 1, 0, 'f'},    {"warmup", 1, 0, 'w'},
                                   {"out", 1, 0, 'o'},      {"help", 0, 0, 'h'},    {0, 0, 0, 0}};
    for (int c; (c = getopt_long(argc, argv, "", opts, NULL)) != -1;) {
        switch (c) {
            case 'c': cpus = optarg; break;
            case 'r': rate = atof(optarg); break;
            case 'D': deadline_us = atof(optarg); break;
            case 'd': duration = atof(optarg); break;
            case 'g': grid_mb = atof(optarg); break;
            case 'l': lookahead = atoi(optarg); break;
            case 'p': points = atoi(optarg); break;
            case 'f': fifo = atoi(optarg); break;
            case 'w': warmup = atol(optarg); break;
            case 'o': out = optarg; break;
            default: usage();
        }
    }
    if (rate <= 0 || grid_mb <= 0 || lookahead < 1 || points < 1) usage();
    uint64_t period = (uint64_t)(1e9 / rate);
    uint64_t rel_deadline = deadline_us > 0 ? (uint64_t)(deadline_us * 1000) : period;

    if (cpus) {
        cpu_set_t set;
        if (mcs_parse_cpus(cpus, &set) < 1) usage();
        if (mcs_pin_thread(mcs_nth_cpu(&set, 0))) perror("pin");
    }
    mcs_set_fifo(fifo);
    mcs_install_signals();

    esdf_t g;
    if (esdf_init(&g, grid_mb)) { perror("esdf"); return 1; }
    enum { TELE_REC = 256, TELE_BYTES = 4 << 20 };
    uint8_t *tele = (uint8_t *)mmap(NULL, TELE_BYTES, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    size_t tele_pos = 0;

    mcs_log_t log;
    size_t cap = (size_t)(rate * (duration > 0 ? duration : 3600) * 1.05) + 1024;
    if (mcs_log_init(&log, "control", cap)) return 1;

    double q[NJ] = {0, -0.785, 0, -2.356, 0, 1.571, 0.785};
    mat4 T[NJ + 1];
    fk(q, T);
    double centre[3] = {T[NJ].m[0][3], T[NJ].m[1][3], T[NJ].m[2][3]};
    double Rd[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) Rd[i][j] = T[NJ].m[i][j];
    const double radius = 0.12, path_period = 4.0, dt = 1.0 / rate, lambda = 0.05;

    fprintf(stderr, "control: %.0f Hz, deadline %.0f us, ESDF %d^3 (%.1f MB), lookahead %d x %d points/link\n",
            rate, rel_deadline / 1e3, g.n, (double)g.n * g.n * g.n * 4 / 1048576, lookahead, points);

    mcs_periodic_t per;
    mcs_periodic_init(&per, period, rel_deadline, duration);
    uint64_t id, rel;
    double min_clear = 1e9, scale_sum = 0;
    while ((rel = mcs_periodic_next(&per, &log, &id))) {
        uint64_t start = mcs_now_ns();

        double t = (rel - per.t0) / 1e9, w = 2 * M_PI / path_period;
        double target[3] = {centre[0], centre[1] + radius * sin(w * t), centre[2] + radius * (1 - cos(w * t))};
        fk(q, T);
        double J[6][NJ];
        jacobian(T, J);
        double e[6] = {target[0] - T[NJ].m[0][3], target[1] - T[NJ].m[1][3], target[2] - T[NJ].m[2][3], 0, 0, 0};
        for (int k = 0; k < 3; k++) {  // orientation error: 0.5 * sum(cur_k x des_k)
            double a[3] = {T[NJ].m[0][k], T[NJ].m[1][k], T[NJ].m[2][k]}, b[3] = {Rd[0][k], Rd[1][k], Rd[2][k]};
            e[3] += 0.5 * (a[1] * b[2] - a[2] * b[1]);
            e[4] += 0.5 * (a[2] * b[0] - a[0] * b[2]);
            e[5] += 0.5 * (a[0] * b[1] - a[1] * b[0]);
        }
        double A[6][6];
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++) {
                double s = 0;
                for (int k = 0; k < NJ; k++) s += J[i][k] * J[j][k];
                A[i][j] = s + (i == j ? lambda * lambda : 0);
            }
        double y[6];
        memcpy(y, e, sizeof y);
        double dq[NJ] = {0};
        if (chol_solve6(A, y) == 0)
            for (int k = 0; k < NJ; k++) {
                double s = 0;
                for (int i = 0; i < 6; i++) s += J[i][k] * y[i];
                dq[k] = s;  // joint displacement toward the target this cycle
            }

        // Safety filter: roll the step forward and check clearance along the way.
        double qn[NJ], clear = 1e9;
        for (int s = 1; s <= lookahead; s++) {
            for (int k = 0; k < NJ; k++) qn[k] = q[k] + dq[k] * s;
            double c = arm_clearance(&g, qn, points);
            if (c < clear) clear = c;
        }
        double scale = clear < 0.02 ? 0.0 : clear < 0.10 ? (clear - 0.02) / 0.08 : 1.0;
        for (int k = 0; k < NJ; k++) {
            q[k] += dq[k] * scale;
            if (q[k] < Q_MIN[k]) q[k] = Q_MIN[k];
            if (q[k] > Q_MAX[k]) q[k] = Q_MAX[k];
        }
        if (clear < min_clear) min_clear = clear;
        scale_sum += scale;

        double *rec = (double *)(tele + tele_pos);  // telemetry: time, q, dq, error, clearance
        rec[0] = t;
        memcpy(rec + 1, q, sizeof q);
        memcpy(rec + 8, dq, sizeof dq);
        memcpy(rec + 15, e, sizeof e);
        rec[21] = clear;
        tele_pos = (tele_pos + TELE_REC) % TELE_BYTES;

        uint64_t end = mcs_now_ns();
        mcs_log_add(&log, id, rel, start, end, rel + rel_deadline, 0);
        (void)dt;
    }
    fprintf(stderr, "control: min clearance %.3f m, mean velocity scale %.3f\n", min_clear,
            log.n ? scale_sum / log.n : 0);
    return mcs_log_finish(&log, out, (size_t)warmup) ? 1 : 0;
}
