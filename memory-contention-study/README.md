# Memory contention study (AGX Orin)

Scripts for the run plan "Memory Contention on AGX Orin: Run Plan"
(https://claude.ai/artifact/VW8memjEnxwToaC9xQeSzv).

### Phase 0: platform setup

`setup-platform.sh` pins the board so the memory subsystem is the only shared resource left.

```bash
# one-time: isolate the workload cores (4-11) and move IRQs to cluster 0, then reboot
./setup-platform.sh boot-params            # dry run, shows the extlinux.conf diff
sudo ./setup-platform.sh boot-params --apply
sudo reboot

# after every boot: MAXN, jetson_clocks, fan max, fixed CPU/GPU/EMC clocks, IRQs, perf access
sudo ./setup-platform.sh apply             # EMC at max; first time from 30W: add --reboot
sudo ./setup-platform.sh apply --emc 2133  # Phase 4 lower EMC step (see `list-emc`)

# before every run (exits 1 on drift), and the state record for the `runs` table
./setup-platform.sh verify [--emc 2133]
./setup-platform.sh snapshot runs/<run_id>/platform.json

# undo
sudo ./setup-platform.sh restore
sudo ./setup-platform.sh boot-params --remove
```

`check-tools` reports whether perf, Nsight Systems, Nsight Compute and the CPU, DSU (per-cluster L3) and SCF PMUs are available.

Notes for this board (JetPack R39.2.1, kernel 6.8 tegra):
- The kernel is built without `CONFIG_NO_HZ_FULL` and `CONFIG_RCU_NOCB_CPU`, so `nohz_full` and `rcu_nocbs` would have no effect. `boot-params` adds only `isolcpus` and `irqaffinity`.
- With `isolcpus=domain`, the scheduler places nothing on CPUs 4-11 by itself. Each workload must be pinned with `taskset`, or with `docker run --cpuset-cpus` for the VLA servers.
- EMC is pinned through `/sys/class/devfreq/bwmgr`, the same node `jetson_clocks` uses. Available rates: 204, 665.6, 2133 and 3199 MHz.
- `verify` treats the lowest passive trip point (70 C) as the throttle threshold; override it with `--temp-limit`.

### Policy request replay

The Orin never talks to the simulator during measurements. RoboLab episodes are recorded once on the sim host (hand `robolab-recording/SIM_HOST_INSTRUCTIONS.md` to Claude there), copied to `recordings/`, and replayed here with `replay/replay.py`. It needs only `uv`, which pulls msgpack, websockets and pyzmq from the script's inline metadata.

```bash
tar -xf recordings/robolab-recordings-<date>.tar -C recordings/
replay/replay.py info recordings/pi05                 # validate, show tasks, payload shapes, recorded latency

# π0.5 server on :8000, GR00T on :5555, both on this board
replay/replay.py run recordings/pi05  --rate auto --duration 600 --cpus 0-3 --out runs/<run_id>/replay
replay/replay.py run recordings/gr00t --rate auto --duration 600 --cpus 0-3 --out runs/<run_id>/replay
```

- The recorded request bytes are sent unchanged. All episodes are loaded into RAM first, and results are written only at the end (or on Ctrl-C), so the client does no disk I/O during a run.
- `--rate auto` sends at `--control-hz` (default 15, DROID) divided by the recorded `open_loop_horizon`, which is 1.875 Hz for horizon 8. `--rate 0` sends back to back for peak throughput. When a reply comes back late, the missed ticks are skipped and counted, the way a fixed-rate controller behaves. `--overrun catchup` sends immediately instead.
- GR00T replays `get_action` and `reset` and never `kill`: a recording that contains `kill`, or an `api_token`, is refused. During the first loop, each response's keys, shapes and dtypes are compared with the recording, which catches a server running the wrong checkpoint or config.
- Output: `calls.csv` (one row per call, `CLOCK_MONOTONIC` ns timestamps, latency, lateness, missed ticks, openpi's `server_timing.infer_ms`) and `summary.json` (p50/p90/p99 per call kind, achieved rate). The first `--warmup` calls (default 10) are excluded from the stats. To line up with perf, record with `perf record -k CLOCK_MONOTONIC`.
- Pin the client to the housekeeping cluster (`--cpus 0-3`), next to the loggers, so it does not compete with the workload cores.
