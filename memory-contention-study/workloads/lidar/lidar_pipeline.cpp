// lidar_pipeline: 10 Hz point-cloud pipeline on real scans, a CPU victim and aggressor.
//
// Replays KITTI Velodyne HDL-64 scans (float32 x, y, z, reflectance; ~120k points per scan) at
// the sensor's native 10 Hz, from RAM, looping the drive. Each job processes one scan:
//   1. voxel-grid downsample (--voxel m): per-thread hash tables of centroid sums, then merged
//   2. ground removal: RANSAC plane fit (--ransac-iters) on the downsampled cloud, inliers dropped
//   3. Euclidean clustering (--cluster-tol m, --min-cluster pts) over a hashed grid, 27-cell search
// Stages 1 and 2 run in parallel on every --cpus entry; the first CPU runs the job loop and
// stage 3. All scans are loaded before the first release; nothing is allocated per job.
//
//   lidar_pipeline --scans .deps/kitti/.../velodyne_points/data --cpus 7,10,11 --duration 180 --out jobs.csv
#include <dirent.h>
#include <getopt.h>
#include <pthread.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "../common/jobs.h"

struct Pt { float x, y, z, r; };

// ----------------------------------------------------------------------------------- thread pool

// Persistent workers released by a barrier: run(fn) calls fn(tid, nthreads) on every thread,
// including the caller as tid 0, and returns when all are done.
class Pool {
public:
    explicit Pool(const std::vector<int> &cpus) : n_((int)cpus.size()), cpus_(cpus) {
        pthread_barrier_init(&start_, nullptr, n_);
        pthread_barrier_init(&done_, nullptr, n_);
        for (int t = 1; t < n_; t++) {
            threads_.emplace_back();
            auto *arg = new std::pair<Pool *, int>(this, t);
            pthread_create(&threads_.back(), nullptr, &Pool::entry, arg);
        }
        if (cpus_[0] >= 0) mcs_pin_thread(cpus_[0]);
    }
    int size() const { return n_; }
    void run(const std::function<void(int, int)> &fn) {
        fn_ = &fn;
        pthread_barrier_wait(&start_);
        fn(0, n_);
        pthread_barrier_wait(&done_);
    }
    void stop() {
        quit_ = true;
        pthread_barrier_wait(&start_);
        for (auto &t : threads_) pthread_join(t, nullptr);
    }

private:
    static void *entry(void *p) {
        auto *a = static_cast<std::pair<Pool *, int> *>(p);
        Pool *self = a->first;
        int tid = a->second;
        delete a;
        if (self->cpus_[tid] >= 0) mcs_pin_thread(self->cpus_[tid]);
        for (;;) {
            pthread_barrier_wait(&self->start_);
            if (self->quit_) return nullptr;
            (*self->fn_)(tid, self->n_);
            pthread_barrier_wait(&self->done_);
        }
    }
    int n_;
    std::vector<int> cpus_;
    std::vector<pthread_t> threads_;
    pthread_barrier_t start_, done_;
    const std::function<void(int, int)> *fn_ = nullptr;
    volatile bool quit_ = false;
};

// ----------------------------------------------------------------------------------- voxel hash

static inline uint64_t voxel_key(int ix, int iy, int iz) {
    return ((uint64_t)(uint32_t)(ix + (1 << 20)) << 42) | ((uint64_t)(uint32_t)(iy + (1 << 20)) << 21) |
           (uint64_t)(uint32_t)(iz + (1 << 20));
}
static inline uint64_t mix(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull; k ^= k >> 33;
    return k;
}

struct VoxelTable {  // open addressing, cleared per job by generation counter
    std::vector<uint64_t> key;
    std::vector<uint32_t> gen;
    std::vector<float> sx, sy, sz;
    std::vector<uint32_t> cnt;
    std::vector<uint32_t> used;  // slots used this generation, for merging
    uint32_t cur = 0, mask = 0;
    void init(size_t pow2) {
        key.assign(pow2, 0); gen.assign(pow2, 0); sx.assign(pow2, 0); sy.assign(pow2, 0); sz.assign(pow2, 0);
        cnt.assign(pow2, 0); used.reserve(pow2); mask = (uint32_t)(pow2 - 1);
    }
    void clear() { cur++; used.clear(); }
    void add(uint64_t k, float x, float y, float z, uint32_t c) {
        uint32_t h = (uint32_t)mix(k) & mask;
        for (;; h = (h + 1) & mask) {
            if (gen[h] != cur) {
                gen[h] = cur; key[h] = k; sx[h] = x; sy[h] = y; sz[h] = z; cnt[h] = c; used.push_back(h);
                return;
            }
            if (key[h] == k) { sx[h] += x; sy[h] += y; sz[h] += z; cnt[h] += c; return; }
        }
    }
};

// ----------------------------------------------------------------------------------- loading

static std::vector<std::vector<Pt>> load_scans(const std::string &dir, size_t max_scans) {
    std::vector<std::string> names;
    DIR *d = opendir(dir.c_str());
    if (!d) { perror(dir.c_str()); exit(1); }
    while (dirent *e = readdir(d)) {
        std::string n = e->d_name;
        if (n.size() > 4 && n.substr(n.size() - 4) == ".bin") names.push_back(n);
    }
    closedir(d);
    std::sort(names.begin(), names.end());
    if (max_scans && names.size() > max_scans) names.resize(max_scans);
    std::vector<std::vector<Pt>> scans;
    for (auto &n : names) {
        FILE *f = fopen((dir + "/" + n).c_str(), "rb");
        if (!f) continue;
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        std::vector<Pt> s(sz / sizeof(Pt));
        if (fread(s.data(), sizeof(Pt), s.size(), f) != s.size()) { fclose(f); continue; }
        fclose(f);
        scans.push_back(std::move(s));
    }
    return scans;
}

// ----------------------------------------------------------------------------------- main

static void usage() {
    fprintf(stderr,
            "usage: lidar_pipeline --scans DIR [--cpus 7,10,11] [--rate 10] [--deadline-ms 100] [--duration 180]\n"
            "                      [--voxel 0.1] [--ransac-iters 60] [--ground-tol 0.15] [--cluster-tol 0.5]\n"
            "                      [--min-cluster 10] [--max-scans 0] [--warmup 20] [--out jobs.csv]\n"
            "  DIR holds KITTI velodyne .bin files (float32 x,y,z,reflectance).\n");
    exit(2);
}

int main(int argc, char **argv) {
    std::string scans_dir, cpus_s = "7,10,11";
    const char *out = nullptr;
    double rate = 10, deadline_ms = 100, duration = 10, voxel = 0.1, ground_tol = 0.15, cluster_tol = 0.5;
    int ransac_iters = 60, min_cluster = 10;
    long warmup = 20;
    size_t max_scans = 0;
    static option opts[] = {{"scans", 1, 0, 's'},       {"cpus", 1, 0, 'c'},        {"rate", 1, 0, 'r'},
                            {"deadline-ms", 1, 0, 'D'}, {"duration", 1, 0, 'd'},    {"voxel", 1, 0, 'v'},
                            {"ransac-iters", 1, 0, 'R'}, {"ground-tol", 1, 0, 'g'}, {"cluster-tol", 1, 0, 't'},
                            {"min-cluster", 1, 0, 'm'}, {"max-scans", 1, 0, 'M'},   {"warmup", 1, 0, 'w'},
                            {"out", 1, 0, 'o'},         {"help", 0, 0, 'h'},        {0, 0, 0, 0}};
    for (int c; (c = getopt_long(argc, argv, "", opts, nullptr)) != -1;) {
        switch (c) {
            case 's': scans_dir = optarg; break;
            case 'c': cpus_s = optarg; break;
            case 'r': rate = atof(optarg); break;
            case 'D': deadline_ms = atof(optarg); break;
            case 'd': duration = atof(optarg); break;
            case 'v': voxel = atof(optarg); break;
            case 'R': ransac_iters = atoi(optarg); break;
            case 'g': ground_tol = atof(optarg); break;
            case 't': cluster_tol = atof(optarg); break;
            case 'm': min_cluster = atoi(optarg); break;
            case 'M': max_scans = (size_t)atol(optarg); break;
            case 'w': warmup = atol(optarg); break;
            case 'o': out = optarg; break;
            default: usage();
        }
    }
    if (scans_dir.empty() || rate <= 0 || voxel <= 0) usage();

    // CPU list keeps its order: the first entry runs the job loop.
    std::vector<int> cpus;
    for (size_t p = 0; p < cpus_s.size();) {
        size_t q = cpus_s.find(',', p);
        std::string tok = cpus_s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        cpu_set_t set;
        if (mcs_parse_cpus(tok.c_str(), &set) < 1) usage();
        for (int i = 0, c; (c = mcs_nth_cpu(&set, i)) >= 0; i++) cpus.push_back(c);
        if (q == std::string::npos) break;
        p = q + 1;
    }
    mcs_install_signals();

    auto scans = load_scans(scans_dir, max_scans);
    if (scans.empty()) { fprintf(stderr, "lidar: no .bin scans in %s\n", scans_dir.c_str()); return 1; }
    size_t max_pts = 0, total = 0;
    for (auto &s : scans) { max_pts = std::max(max_pts, s.size()); total += s.size(); }

    Pool pool(cpus);
    const int nt = pool.size();
    size_t table = 1;
    while (table < max_pts * 2) table <<= 1;
    std::vector<VoxelTable> local(nt);
    for (auto &t : local) t.init(table);
    VoxelTable merged;
    merged.init(table);
    std::vector<float> dx(max_pts), dy(max_pts), dz(max_pts);  // downsampled cloud
    std::vector<uint32_t> best_count(nt);
    std::vector<float> best_plane(nt * 4);
    // clustering grid: hash of cell key -> compact cell index, then counting-sort points by cell
    struct Cell { uint64_t key; uint32_t idx, gen; };
    const size_t cell_cap = table;
    std::vector<Cell> cells(cell_cap, Cell{0, 0, 0});
    uint32_t cell_gen = 0;
    std::vector<uint32_t> pcell(max_pts), cstart(max_pts + 1), cfill(max_pts), order(max_pts), label(max_pts),
        stack(max_pts);

    mcs_log_t log;
    size_t cap = (size_t)(rate * (duration > 0 ? duration : 3600) * 1.05) + 64;
    if (mcs_log_init(&log, "lidar", cap)) return 1;
    fprintf(stderr, "lidar: %zu scans (%.0f k points avg, %.0f MB in RAM), %.0f Hz, %d thread(s) on %s, voxel %.2f m\n",
            scans.size(), total / 1e3 / scans.size(), total * sizeof(Pt) / 1048576.0, rate, nt, cpus_s.c_str(), voxel);

    uint64_t period = (uint64_t)(1e9 / rate), rel_deadline = (uint64_t)(deadline_ms * 1e6);
    mcs_periodic_t per;
    mcs_periodic_init(&per, period, rel_deadline, duration);
    uint64_t id, rel;
    double sum_in = 0, sum_ds = 0, sum_ng = 0, sum_cl = 0;
    long jobs = 0;
    const float inv = (float)(1.0 / voxel);
    while ((rel = mcs_periodic_next(&per, &log, &id))) {
        uint64_t start = mcs_now_ns();
        const std::vector<Pt> &scan = scans[id % scans.size()];
        const size_t n = scan.size();

        // 1. voxel downsample, in parallel then merged
        pool.run([&](int t, int T) {
            VoxelTable &vt = local[t];
            vt.clear();
            size_t a = n * t / T, b = n * (t + 1) / T;
            for (size_t i = a; i < b; i++) {
                const Pt &p = scan[i];
                vt.add(voxel_key((int)floorf(p.x * inv), (int)floorf(p.y * inv), (int)floorf(p.z * inv)), p.x, p.y, p.z, 1);
            }
        });
        merged.clear();
        for (int t = 0; t < nt; t++) {
            VoxelTable &vt = local[t];
            for (uint32_t h : vt.used) merged.add(vt.key[h], vt.sx[h], vt.sy[h], vt.sz[h], vt.cnt[h]);
        }
        size_t m = 0;
        for (uint32_t h : merged.used) {
            float c = (float)merged.cnt[h];
            dx[m] = merged.sx[h] / c; dy[m] = merged.sy[h] / c; dz[m] = merged.sz[h] / c;
            m++;
        }

        // 2. RANSAC ground plane: each thread scores its share of hypotheses over all points
        pool.run([&](int t, int T) {
            uint64_t seed = mix(id * 977 + t + 1);
            uint32_t best = 0;
            float bp[4] = {0, 0, 1, 0};
            for (int it = t; it < ransac_iters; it += T) {
                size_t i0, i1, i2;
                // sample from points below the sensor (z < -1 m in KITTI's frame) to find the ground quickly
                int tries = 0;
                do {
                    seed = mix(seed); i0 = seed % m; seed = mix(seed); i1 = seed % m; seed = mix(seed); i2 = seed % m;
                } while ((dz[i0] > -1.0f || dz[i1] > -1.0f || dz[i2] > -1.0f) && ++tries < 64);
                float ux = dx[i1] - dx[i0], uy = dy[i1] - dy[i0], uz = dz[i1] - dz[i0];
                float vx = dx[i2] - dx[i0], vy = dy[i2] - dy[i0], vz = dz[i2] - dz[i0];
                float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
                float len = sqrtf(nx * nx + ny * ny + nz * nz);
                if (len < 1e-6f) continue;
                nx /= len; ny /= len; nz /= len;
                if (fabsf(nz) < 0.9f) continue;  // ground is roughly horizontal
                float dd = -(nx * dx[i0] + ny * dy[i0] + nz * dz[i0]);
                uint32_t cnt = 0;
                for (size_t i = 0; i < m; i++)
                    cnt += fabsf(nx * dx[i] + ny * dy[i] + nz * dz[i] + dd) < (float)ground_tol;
                if (cnt > best) { best = cnt; bp[0] = nx; bp[1] = ny; bp[2] = nz; bp[3] = dd; }
            }
            best_count[t] = best;
            std::copy(bp, bp + 4, &best_plane[t * 4]);
        });
        int bt = (int)(std::max_element(best_count.begin(), best_count.end()) - best_count.begin());
        const float *pl = &best_plane[bt * 4];
        size_t ng = 0;
        for (size_t i = 0; i < m; i++) {
            bool g = best_count[bt] > 0 && fabsf(pl[0] * dx[i] + pl[1] * dy[i] + pl[2] * dz[i] + pl[3]) < (float)ground_tol;
            if (!g) { dx[ng] = dx[i]; dy[ng] = dy[i]; dz[ng] = dz[i]; ng++; }  // compact in place
        }

        // 3. Euclidean clustering: counting-sort points into cells (size = tolerance), BFS over 27 neighbours
        const float cinv = (float)(1.0 / cluster_tol), tol2 = (float)(cluster_tol * cluster_tol);
        cell_gen++;
        uint32_t ncells = 0;
        auto cell_of = [&](uint64_t k, bool create) -> int64_t {
            uint32_t h = (uint32_t)mix(k) & (uint32_t)(cell_cap - 1);
            for (;; h = (h + 1) & (uint32_t)(cell_cap - 1)) {
                Cell &c = cells[h];
                if (c.gen != cell_gen) {
                    if (!create) return -1;
                    c.gen = cell_gen; c.key = k; c.idx = ncells++;
                    return c.idx;
                }
                if (c.key == k) return c.idx;
            }
        };
        for (size_t i = 0; i < ng; i++)
            pcell[i] = (uint32_t)cell_of(voxel_key((int)floorf(dx[i] * cinv), (int)floorf(dy[i] * cinv),
                                                   (int)floorf(dz[i] * cinv)), true);
        std::fill(cstart.begin(), cstart.begin() + ncells + 1, 0);
        for (size_t i = 0; i < ng; i++) cstart[pcell[i] + 1]++;
        for (uint32_t c = 0; c < ncells; c++) cstart[c + 1] += cstart[c];
        std::copy(cstart.begin(), cstart.begin() + ncells, cfill.begin());
        for (size_t i = 0; i < ng; i++) order[cfill[pcell[i]]++] = (uint32_t)i;
        std::fill(label.begin(), label.begin() + ng, 0);
        uint32_t clusters = 0, lab = 0;
        for (size_t s = 0; s < ng; s++) {
            if (label[s]) continue;
            lab++;
            uint32_t sp = 0, size = 0;
            stack[sp++] = (uint32_t)s;
            label[s] = lab;
            while (sp) {
                uint32_t i = stack[--sp];
                size++;
                int cx = (int)floorf(dx[i] * cinv), cy = (int)floorf(dy[i] * cinv), cz = (int)floorf(dz[i] * cinv);
                for (int ox = -1; ox <= 1; ox++)
                    for (int oy = -1; oy <= 1; oy++)
                        for (int oz = -1; oz <= 1; oz++) {
                            int64_t c = cell_of(voxel_key(cx + ox, cy + oy, cz + oz), false);
                            if (c < 0) continue;
                            for (uint32_t k = cstart[c]; k < cstart[c + 1]; k++) {
                                uint32_t j = order[k];
                                if (label[j]) continue;
                                float ex = dx[j] - dx[i], ey = dy[j] - dy[i], ez = dz[j] - dz[i];
                                if (ex * ex + ey * ey + ez * ez <= tol2) { label[j] = lab; stack[sp++] = j; }
                            }
                        }
            }
            if ((int)size >= min_cluster) clusters++;
        }

        uint64_t end = mcs_now_ns();
        mcs_log_add(&log, id, rel, start, end, rel + rel_deadline, 0);
        sum_in += n; sum_ds += m; sum_ng += ng; sum_cl += clusters; jobs++;
    }
    pool.stop();
    if (jobs)
        fprintf(stderr, "lidar: mean per scan: %.0f points in, %.0f after voxel, %.0f after ground removal, %.1f clusters\n",
                sum_in / jobs, sum_ds / jobs, sum_ng / jobs, sum_cl / jobs);
    return mcs_log_finish(&log, out, (size_t)warmup) ? 1 : 0;
}
