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
