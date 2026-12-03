#!/usr/bin/env bash
#
# setup-platform.sh — Phase 0 platform configuration for the AGX Orin
# memory-contention study.
#
# Pins everything so that the memory subsystem is the only shared resource
# left between workloads:
#   * power mode MAXN (all 12 cores online), jetson_clocks, fan at max
#   * CPU governor "performance", scaling_min = scaling_max = cpuinfo_max
#   * GPU devfreq min = max = top rate
#   * VIC (camera preprocessing engine) devfreq min = max = top rate
#   * EMC pinned via the bwmgr devfreq node (max by default, or a lower fixed
#     step for the Phase 4 EMC sweep)
#   * all movable IRQs on the housekeeping cluster, irqbalance stopped
#   * perf_event_paranoid = -1 so per-workload PMU counting works
#
# Boot-time isolation (isolcpus on the workload cores) needs a kernel command
# line change and a reboot; that is the separate `boot-params` command.
#
# Core map (see the run plan):
#   cluster 0, CPUs 0-3   housekeeping, IRQs, loggers, CPU aggressor
#   cluster 1, CPUs 4-7   control loop, camera, lidar
#   cluster 2, CPUs 8-11  VLA host threads, lidar workers

set -euo pipefail

HOUSEKEEPING_CPUS="0-3"
WORKLOAD_CPUS="4-11"
ALL_CPUS="0-11"

STATE_DIR="${MCS_STATE_DIR:-/var/lib/memory-contention-study}"
EXTLINUX="/boot/extlinux/extlinux.conf"
NVPMODEL_CONF="/etc/nvpmodel.conf"

CPU_SYSFS="/sys/devices/system/cpu"
GPU_DEVFREQ="/sys/class/devfreq/17000000.gpu"
VIC_DEVFREQ="/sys/class/devfreq/15340000.vic"
EMC_DEVFREQ="/sys/class/devfreq/bwmgr"
FAN_PWM="$(ls /sys/devices/platform/pwm-fan*/hwmon/hwmon*/pwm1 2>/dev/null | head -n1 || true)"

usage() {
    cat <<'USAGE'
Usage: setup-platform.sh <command> [options]

Commands:
  apply [--emc RATE] [--reboot]
                            Configure the platform (root). Saves the prior
                            state on first use so `restore` can undo it.
                            If switching to MAXN needs a reboot, --reboot
                            lets nvpmodel reboot now; without it apply stops
                            and says so. Run apply again after the reboot.
  restore                   Undo `apply` from the saved state (root).
  verify [--emc RATE] [--temp-limit C]
                            Check the platform is still pinned; exit 1 on
                            drift. Run before every measurement run.
  snapshot [FILE]           Write the platform state as JSON (stdout by
                            default), for the per-run `runs` record.
  list-emc                  Show available EMC rates and the two lower fixed
                            steps to use in Phase 4.
  boot-params [--apply | --remove]
                            Show, add or remove the isolcpus/irqaffinity
                            kernel arguments in extlinux.conf (root for
                            --apply/--remove; takes effect after reboot).
  check-tools               Check perf, Nsight Systems, Nsight Compute and
                            the PMUs the study relies on.

RATE is "max", a rate in MHz (e.g. 2133, 665.6) or in Hz; it must be one of
the rates `list-emc` prints. --temp-limit defaults to the lowest passive
(throttle) trip point of the SoC thermal zones.

Environment:
  MCS_STATE_DIR             Where `apply` saves the prior state
                            (default /var/lib/memory-contention-study).
USAGE
}

say()   { printf '%s\n' "$*"; }
head2() { printf '\n== %s\n' "$*"; }
die()   { printf 'error: %s\n' "$*" >&2; exit 1; }

require_root() {
    [[ $EUID -eq 0 ]] || die "'$1' must run as root (sudo $0 $1 ...)"
}

# Expand "0-3,8" into "0 1 2 3 8".
expand_cpus() {
    local part out=()
    IFS=',' read -ra parts <<< "$1"
    for part in "${parts[@]}"; do
        if [[ $part == *-* ]]; then
            out+=($(seq "${part%-*}" "${part#*-}"))
        else
            out+=("$part")
        fi
    done
    echo "${out[@]}"
}

# Hex affinity mask for a CPU list, e.g. 0-3 -> f.
cpus_to_mask() {
    local mask=0 c
    for c in $(expand_cpus "$1"); do mask=$(( mask | (1 << c) )); done
    printf '%x' "$mask"
}

maxn_mode_id() {
    sed -nE 's/^<[[:space:]]*POWER_MODEL[[:space:]]+ID=([0-9]+)[[:space:]]+NAME=MAXN[[:space:]]*>.*/\1/p' \
        "$NVPMODEL_CONF" | head -n1
}

current_mode_name() { nvpmodel -q 2>/dev/null | sed -nE 's/^NV Power Mode: (.*)/\1/p'; }
current_mode_id()   { nvpmodel -q 2>/dev/null | sed -n '2p' | tr -d '[:space:]'; }

emc_rates()   { tr ' ' '\n' < "$EMC_DEVFREQ/available_frequencies" | sed '/^$/d' | sort -n; }
gpu_top()     { tr ' ' '\n' < "$GPU_DEVFREQ/available_frequencies" | sed '/^$/d' | sort -n | tail -n1; }
vic_rates()   { tr ' ' '\n' < "$VIC_DEVFREQ/available_frequencies" | sed '/^$/d' | sort -n; }
hz_to_mhz()   { awk -v hz="$1" 'BEGIN { printf "%g", hz / 1e6 }'; }

# Resolve a user-supplied EMC rate to one of the available rates, in Hz.
resolve_emc() {
    local want="$1" hz r
    if [[ $want == max ]]; then
        emc_rates | tail -n1
        return
    fi
    [[ $want =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "bad EMC rate '$want'"
    hz=$(awk -v v="$want" 'BEGIN { if (v < 100000) v *= 1e6; printf "%.0f", v }')
    for r in $(emc_rates); do
        [[ $r == "$hz" ]] && { echo "$r"; return; }
    done
    die "EMC rate '$want' is not available; choose one of: $(emc_rates | while read -r r; do printf '%s ' "$(hz_to_mhz "$r")"; done)MHz"
}

# Lowest passive trip point across thermal zones, in degrees C.
default_temp_limit() {
    local z i lim=999
    for z in /sys/class/thermal/thermal_zone*; do
        for i in "$z"/trip_point_*_type; do
            [[ $(cat "$i" 2>/dev/null) == passive ]] || continue
            local t
            t=$(cat "${i%_type}_temp" 2>/dev/null) || continue
            (( t / 1000 < lim )) && lim=$(( t / 1000 ))
        done
    done
    echo "$lim"
}

kernel_has() { zcat /proc/config.gz 2>/dev/null | grep -q "^$1=y"; }

# ---------------------------------------------------------------- apply ----

save_state() {
    if [[ -f $STATE_DIR/saved ]]; then
        say "prior state already saved in $STATE_DIR (from an earlier apply); keeping it"
        return
    fi
    mkdir -p "$STATE_DIR"
    current_mode_id > "$STATE_DIR/nvpmodel_mode"
    # Offline cores (8-11 outside MAXN) make jetson_clocks print "Device or
    # resource busy" for their cpufreq files; that is expected noise.
    jetson_clocks --store "$STATE_DIR/l4t_dfs.conf" 2>&1 >/dev/null \
        | grep -v 'Device or resource busy' >&2 || true
    [[ -s $STATE_DIR/l4t_dfs.conf ]] || die "jetson_clocks --store wrote nothing to $STATE_DIR/l4t_dfs.conf"
    cat "$CPU_SYSFS"/cpufreq/policy*/scaling_governor 2>/dev/null > "$STATE_DIR/cpu_governors" || true
    # jetson_clocks does not manage the VIC, so save its window here.
    printf '%s %s\n' "$(cat "$VIC_DEVFREQ/min_freq")" "$(cat "$VIC_DEVFREQ/max_freq")" > "$STATE_DIR/vic_freq"
    cat /proc/sys/kernel/perf_event_paranoid > "$STATE_DIR/perf_event_paranoid"
    cat /proc/irq/default_smp_affinity > "$STATE_DIR/default_smp_affinity"
    : > "$STATE_DIR/irq_affinity"
    local f
    for f in /proc/irq/[0-9]*/smp_affinity_list; do
        printf '%s %s\n' "$f" "$(cat "$f")" >> "$STATE_DIR/irq_affinity"
    done
    systemctl is-active irqbalance > "$STATE_DIR/irqbalance" 2>/dev/null || true
    date -Is > "$STATE_DIR/saved"
    say "saved prior state to $STATE_DIR"
}

set_power_mode() {
    local reboot_ok="$1" id out
    id=$(maxn_mode_id)
    [[ -n $id ]] || die "no MAXN power model in $NVPMODEL_CONF"
    if [[ $(current_mode_id) != "$id" ]]; then
        say "switching power mode $(current_mode_name) -> MAXN (id $id)"
        # When the switch needs a reboot, nvpmodel asks first, and answering
        # anything but YES drops the request entirely (the mode is not kept
        # for the next boot). So answer no, and if a reboot was needed, either
        # let nvpmodel --force reboot or stop with instructions.
        out=$(echo no | nvpmodel -m "$id" 2>&1) || true
        if grep -q 'Reboot required' <<< "$out"; then
            if [[ $reboot_ok -eq 1 ]]; then
                say "MAXN needs a reboot; rebooting now via nvpmodel --force."
                say "Run apply again after the reboot."
                nvpmodel -m "$id" --force
                exit 0
            fi
            die "switching to MAXN needs a reboot. Run 'sudo $0 apply --reboot' (reboots now), then run apply again"
        fi
    fi
    if [[ $(current_mode_id) != "$id" || $(cat "$CPU_SYSFS/online") != "$ALL_CPUS" ]]; then
        die "MAXN is not fully active (mode: $(current_mode_name), online CPUs: $(cat "$CPU_SYSFS/online")); reboot and run apply again"
    fi
    say "power mode MAXN, CPUs $ALL_CPUS online"
}

pin_cpus() {
    local p max
    for p in "$CPU_SYSFS"/cpufreq/policy*; do
        echo performance > "$p/scaling_governor"
        max=$(cat "$p/cpuinfo_max_freq")
        echo "$max" > "$p/scaling_max_freq"
        echo "$max" > "$p/scaling_min_freq"
    done
    say "CPU governor performance, all policies fixed at $(hz_to_mhz "$(( max * 1000 ))") MHz"
}

pin_gpu() {
    local top
    top=$(gpu_top)
    echo "$top" > "$GPU_DEVFREQ/max_freq"
    echo "$top" > "$GPU_DEVFREQ/min_freq"
    say "GPU fixed at $(hz_to_mhz "$top") MHz"
}

pin_vic() {
    local top
    top=$(vic_rates | tail -n1)
    echo "$top" > "$VIC_DEVFREQ/max_freq"
    echo "$top" > "$VIC_DEVFREQ/min_freq"
    say "VIC fixed at $(hz_to_mhz "$top") MHz"
}

pin_emc() {
    local target="$1"
    # Open the window fully, then close it on the target, so the write order
    # never asks for min > max.
    emc_rates | head -n1 > "$EMC_DEVFREQ/min_freq"
    echo "$target" > "$EMC_DEVFREQ/max_freq"
    echo "$target" > "$EMC_DEVFREQ/min_freq"
    say "EMC fixed at $(hz_to_mhz "$target") MHz (current $(hz_to_mhz "$(cat "$EMC_DEVFREQ/cur_freq")") MHz)"
}

move_irqs() {
    local mask moved=0 fixed=0 f
    mask=$(cpus_to_mask "$HOUSEKEEPING_CPUS")
    if systemctl is-active --quiet irqbalance 2>/dev/null; then
        systemctl stop irqbalance
        say "stopped irqbalance"
    fi
    echo "$mask" > /proc/irq/default_smp_affinity
    for f in /proc/irq/[0-9]*/smp_affinity_list; do
        if echo "$HOUSEKEEPING_CPUS" > "$f" 2>/dev/null; then
            moved=$((moved + 1))
        else
            fixed=$((fixed + 1))   # per-CPU or managed IRQs cannot be moved
        fi
    done
    say "IRQs: $moved moved to CPUs $HOUSEKEEPING_CPUS, $fixed not movable (per-CPU/managed)"
}

cmd_apply() {
    local emc=max reboot_ok=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --emc) emc="$2"; shift ;;
            --reboot) reboot_ok=1 ;;
            *) die "unknown option for apply: $1" ;;
        esac
        shift
    done
    require_root apply
    local emc_hz
    emc_hz=$(resolve_emc "$emc")

    head2 "save prior state"
    save_state
    head2 "power mode"
    set_power_mode "$reboot_ok"
    head2 "clocks"
    # jetson_clocks first: it also disables CPU idle states and GPU railgating
    # and takes the fan off nvfancontrol. The explicit pins below then make
    # the governors and the EMC step exactly what the plan specifies.
    jetson_clocks --fan
    pin_cpus
    pin_gpu
    pin_vic
    pin_emc "$emc_hz"
    [[ -n $FAN_PWM ]] && say "fan PWM $(cat "$FAN_PWM")/255"
    head2 "IRQs"
    move_irqs
    head2 "perf"
    echo -1 > /proc/sys/kernel/perf_event_paranoid
    say "perf_event_paranoid = -1"

    head2 "verify"
    cmd_verify --emc "$emc"
}

# -------------------------------------------------------------- restore ----

cmd_restore() {
    require_root restore
    [[ -f $STATE_DIR/saved ]] || die "no saved state in $STATE_DIR; nothing to restore"

    head2 "power mode"
    local mode
    mode=$(cat "$STATE_DIR/nvpmodel_mode")
    local out
    if [[ -n $mode && $(current_mode_id) != "$mode" ]]; then
        out=$(echo no | nvpmodel -m "$mode" 2>&1) || true
        if grep -q 'Reboot required' <<< "$out"; then
            say "power mode $mode needs a reboot; restoring everything else now."
            say "Afterwards run 'sudo nvpmodel -m $mode --force' (reboots)."
        fi
    fi
    say "power mode $(current_mode_name)"

    head2 "clocks"
    jetson_clocks --restore "$STATE_DIR/l4t_dfs.conf"
    local i=0 gov
    local -a govs
    mapfile -t govs < "$STATE_DIR/cpu_governors"
    for p in "$CPU_SYSFS"/cpufreq/policy*; do
        gov=${govs[$i]:-schedutil}
        echo "$gov" > "$p/scaling_governor" 2>/dev/null || true
        i=$((i + 1))
    done
    # The EMC and GPU windows are restored by jetson_clocks; reopen the EMC
    # max in case a Phase 4 step lowered it.
    emc_rates | tail -n1 > "$EMC_DEVFREQ/max_freq"
    # VIC: the saved window, or the full range if apply ran before the VIC
    # was managed by this script.
    local vmin vmax
    if [[ -f $STATE_DIR/vic_freq ]]; then
        read -r vmin vmax < "$STATE_DIR/vic_freq"
    else
        vmin=$(vic_rates | head -n1); vmax=$(vic_rates | tail -n1)
    fi
    echo "$vmin" > "$VIC_DEVFREQ/min_freq"
    echo "$vmax" > "$VIC_DEVFREQ/max_freq"
    say "clocks restored from $STATE_DIR/l4t_dfs.conf"

    head2 "IRQs and perf"
    cat "$STATE_DIR/default_smp_affinity" > /proc/irq/default_smp_affinity
    local f aff
    while read -r f aff; do
        [[ -e $f ]] && echo "$aff" > "$f" 2>/dev/null || true
    done < "$STATE_DIR/irq_affinity"
    [[ $(cat "$STATE_DIR/irqbalance" 2>/dev/null) == active ]] && systemctl start irqbalance
    cat "$STATE_DIR/perf_event_paranoid" > /proc/sys/kernel/perf_event_paranoid
    say "IRQ affinities and perf_event_paranoid restored"

    rm -f "$STATE_DIR"/{saved,nvpmodel_mode,l4t_dfs.conf,cpu_governors,vic_freq,perf_event_paranoid,default_smp_affinity,irq_affinity,irqbalance}
    say "done; boot parameters are unchanged (use 'boot-params --remove')"
}

# --------------------------------------------------------------- verify ----

FAILS=0
WARNS=0
pass() { printf '  ok    %s\n' "$*"; }
fail() { printf '  FAIL  %s\n' "$*"; FAILS=$((FAILS + 1)); }
warn() { printf '  warn  %s\n' "$*"; WARNS=$((WARNS + 1)); }
check() { local desc="$1"; shift; if "$@"; then pass "$desc"; else fail "$desc"; fi; }

cmd_verify() {
    local emc=max limit=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --emc) emc="$2"; shift ;;
            --temp-limit) limit="$2"; shift ;;
            *) die "unknown option for verify: $1" ;;
        esac
        shift
    done
    [[ -n $limit ]] || limit=$(default_temp_limit)
    local emc_hz
    emc_hz=$(resolve_emc "$emc")
    FAILS=0; WARNS=0

    check "power mode MAXN (is: $(current_mode_name))" [ "$(current_mode_name)" = MAXN ]
    check "CPUs $ALL_CPUS online (is: $(cat "$CPU_SYSFS/online"))" [ "$(cat "$CPU_SYSFS/online")" = "$ALL_CPUS" ]

    local p name gov mn mx top
    for p in "$CPU_SYSFS"/cpufreq/policy*; do
        name=$(basename "$p")
        gov=$(cat "$p/scaling_governor" 2>/dev/null) || { fail "$name unreadable (cluster offline?)"; continue; }
        mn=$(cat "$p/scaling_min_freq"); mx=$(cat "$p/scaling_max_freq"); top=$(cat "$p/cpuinfo_max_freq")
        check "$name governor performance, min=max=$top kHz (is: $gov $mn/$mx)" \
            [ "$gov" = performance -a "$mn" = "$top" -a "$mx" = "$top" ]
    done

    local c s idle_on=""
    for c in $(expand_cpus "$(cat "$CPU_SYSFS/online")"); do
        for s in "$CPU_SYSFS/cpu$c"/cpuidle/state[1-9]*; do
            [[ -e $s/disable ]] || continue
            [[ $(cat "$s/disable") == 1 ]] || idle_on+=" cpu$c/$(cat "$s/name")"
        done
    done
    check "deep CPU idle states disabled${idle_on:+ (enabled:$idle_on)}" [ -z "$idle_on" ]

    top=$(gpu_top); mn=$(cat "$GPU_DEVFREQ/min_freq"); mx=$(cat "$GPU_DEVFREQ/max_freq")
    check "GPU min=max=$(hz_to_mhz "$top") MHz (is: $(hz_to_mhz "$mn")/$(hz_to_mhz "$mx"))" \
        [ "$mn" = "$top" -a "$mx" = "$top" ]

    top=$(vic_rates | tail -n1); mn=$(cat "$VIC_DEVFREQ/min_freq"); mx=$(cat "$VIC_DEVFREQ/max_freq")
    check "VIC min=max=$(hz_to_mhz "$top") MHz (is: $(hz_to_mhz "$mn")/$(hz_to_mhz "$mx"))" \
        [ "$mn" = "$top" -a "$mx" = "$top" ]

    mn=$(cat "$EMC_DEVFREQ/min_freq"); mx=$(cat "$EMC_DEVFREQ/max_freq"); local cur
    cur=$(cat "$EMC_DEVFREQ/cur_freq")
    check "EMC min=max=cur=$(hz_to_mhz "$emc_hz") MHz (is: $(hz_to_mhz "$mn")/$(hz_to_mhz "$mx")/$(hz_to_mhz "$cur"))" \
        [ "$mn" = "$emc_hz" -a "$mx" = "$emc_hz" -a "$cur" = "$emc_hz" ]

    if [[ -n $FAN_PWM ]]; then
        check "fan PWM 255 (is: $(cat "$FAN_PWM"))" [ "$(cat "$FAN_PWM")" = 255 ]
    else
        warn "no pwm-fan node found"
    fi

    local cmdline
    cmdline=$(cat /proc/cmdline)
    check "kernel cmdline isolates CPUs $WORKLOAD_CPUS (isolcpus)" \
        grep -qE "(^| )isolcpus=([a-z_]+,)*$WORKLOAD_CPUS( |$)" /proc/cmdline
    check "kernel cmdline irqaffinity=$HOUSEKEEPING_CPUS" \
        grep -qE "(^| )irqaffinity=$HOUSEKEEPING_CPUS( |$)" /proc/cmdline
    kernel_has CONFIG_NO_HZ_FULL || warn "kernel built without CONFIG_NO_HZ_FULL: nohz_full has no effect"
    kernel_has CONFIG_RCU_NOCB_CPU || warn "kernel built without CONFIG_RCU_NOCB_CPU: rcu_nocbs has no effect"

    check "irqbalance not running" bash -c '! systemctl is-active --quiet irqbalance'

    local z t hot=""
    for z in /sys/class/thermal/thermal_zone*; do
        t=$(cat "$z/temp" 2>/dev/null) || continue
        (( t / 1000 >= limit )) && hot+=" $(cat "$z/type")=$((t / 1000))C"
    done
    check "all thermal zones below ${limit} C${hot:+ (hot:$hot)}" [ -z "$hot" ]

    local par
    par=$(cat /proc/sys/kernel/perf_event_paranoid)
    [[ $par -le 0 ]] && pass "perf_event_paranoid $par" \
        || warn "perf_event_paranoid $par: per-workload PMU counting needs <= 0"

    say ""
    if [[ $FAILS -gt 0 ]]; then
        say "verify: $FAILS failed, $WARNS warnings"
        return 1
    fi
    say "verify: all checks passed, $WARNS warnings"
}

# ------------------------------------------------------------- snapshot ----

json_str() { printf '"%s"' "${1//\"/\\\"}"; }

cmd_snapshot() {
    local out="${1:-/dev/stdout}"
    {
        printf '{\n'
        printf '  "time": %s,\n' "$(json_str "$(date -Is)")"
        printf '  "power_mode": %s,\n' "$(json_str "$(current_mode_name)")"
        printf '  "cpus_online": %s,\n' "$(json_str "$(cat "$CPU_SYSFS/online")")"
        printf '  "cpufreq": {'
        local p sep=""
        for p in "$CPU_SYSFS"/cpufreq/policy*; do
            [[ -r $p/scaling_governor ]] && cat "$p/scaling_governor" >/dev/null 2>&1 || continue
            printf '%s\n    "%s": {"cpus": %s, "governor": %s, "min_khz": %s, "max_khz": %s, "cur_khz": %s}' \
                "$sep" "$(basename "$p")" "$(json_str "$(cat "$p/related_cpus" | xargs)")" \
                "$(json_str "$(cat "$p/scaling_governor")")" "$(cat "$p/scaling_min_freq")" \
                "$(cat "$p/scaling_max_freq")" "$(cat "$p/scaling_cur_freq")"
            sep=","
        done
        printf '\n  },\n'
        printf '  "gpu_hz": {"min": %s, "max": %s, "cur": %s},\n' \
            "$(cat "$GPU_DEVFREQ/min_freq")" "$(cat "$GPU_DEVFREQ/max_freq")" "$(cat "$GPU_DEVFREQ/cur_freq")"
        printf '  "vic_hz": {"min": %s, "max": %s, "cur": %s},\n' \
            "$(cat "$VIC_DEVFREQ/min_freq")" "$(cat "$VIC_DEVFREQ/max_freq")" "$(cat "$VIC_DEVFREQ/cur_freq")"
        printf '  "emc_hz": {"min": %s, "max": %s, "cur": %s},\n' \
            "$(cat "$EMC_DEVFREQ/min_freq")" "$(cat "$EMC_DEVFREQ/max_freq")" "$(cat "$EMC_DEVFREQ/cur_freq")"
        printf '  "fan_pwm": %s,\n' "$([[ -n $FAN_PWM ]] && cat "$FAN_PWM" || echo null)"
        printf '  "temps_c": {'
        local z t sep=""
        for z in /sys/class/thermal/thermal_zone*; do
            t=$(cat "$z/temp" 2>/dev/null) || continue
            printf '%s"%s": %s' "$sep" "$(cat "$z/type")" "$(awk -v t="$t" 'BEGIN { printf "%.1f", t / 1000 }')"
            sep=", "
        done
        printf '},\n'
        printf '  "perf_event_paranoid": %s,\n' "$(cat /proc/sys/kernel/perf_event_paranoid)"
        printf '  "cmdline": %s\n' "$(json_str "$(cat /proc/cmdline | xargs)")"
        printf '}\n'
    } > "$out"
}

# ------------------------------------------------------------- list-emc ----

cmd_list_emc() {
    local cur rates
    cur=$(cat "$EMC_DEVFREQ/cur_freq")
    mapfile -t rates < <(emc_rates)
    say "EMC rates from $EMC_DEVFREQ/available_frequencies:"
    local r
    for r in "${rates[@]}"; do
        printf '  %8s MHz%s\n' "$(hz_to_mhz "$r")" "$([[ $r == "$cur" ]] && echo '  (current)')"
    done
    local n=${#rates[@]}
    if (( n >= 3 )); then
        say ""
        say "Phase 4 lower steps (the two below max): $(hz_to_mhz "${rates[n-2]}") and $(hz_to_mhz "${rates[n-3]}") MHz"
        say "  sudo $0 apply --emc $(hz_to_mhz "${rates[n-2]}")"
    fi
}

# ---------------------------------------------------------- boot-params ----

isolation_args() {
    local a="isolcpus=managed_irq,domain,$WORKLOAD_CPUS irqaffinity=$HOUSEKEEPING_CPUS"
    kernel_has CONFIG_NO_HZ_FULL && a+=" nohz_full=$WORKLOAD_CPUS"
    kernel_has CONFIG_RCU_NOCB_CPU && a+=" rcu_nocbs=$WORKLOAD_CPUS"
    echo "$a"
}

# Rewrite the APPEND line of the DEFAULT label: drop any existing isolation
# arguments, then append $2 (empty to remove only).
rewrite_extlinux() {
    local src="$1" add="$2"
    awk -v add="$add" '
        /^[[:space:]]*DEFAULT[[:space:]]/ { def = $2 }
        /^[[:space:]]*LABEL[[:space:]]/   { inlabel = ($2 == def); done = 0 }
        inlabel && !done && /^[[:space:]]*APPEND[[:space:]]/ {
            line = ""
            for (i = 1; i <= NF; i++)
                if ($i !~ /^(isolcpus|irqaffinity|nohz_full|rcu_nocbs)=/)
                    line = line (line == "" ? "" : " ") $i
            match($0, /^[[:space:]]*/)
            $0 = substr($0, 1, RLENGTH) line (add == "" ? "" : " " add)
            done = 1
        }
        { print }
    ' "$src"
}

cmd_boot_params() {
    local mode=show
    case "${1:-}" in
        --apply)  mode=apply ;;
        --remove) mode=remove ;;
        "") ;;
        *) die "unknown option for boot-params: $1" ;;
    esac
    local add=""
    [[ $mode != remove ]] && add=$(isolation_args)

    say "kernel arguments for the study: $(isolation_args)"
    kernel_has CONFIG_NO_HZ_FULL   || say "  (nohz_full left out: kernel built without CONFIG_NO_HZ_FULL)"
    kernel_has CONFIG_RCU_NOCB_CPU || say "  (rcu_nocbs left out: kernel built without CONFIG_RCU_NOCB_CPU)"
    say ""

    local tmp
    tmp=$(mktemp)
    # shellcheck disable=SC2064  # expand $tmp now
    trap "rm -f '$tmp'" EXIT
    rewrite_extlinux "$EXTLINUX" "$add" > "$tmp"
    if cmp -s "$EXTLINUX" "$tmp"; then
        say "$EXTLINUX already matches; nothing to change"
        return
    fi
    diff -u "$EXTLINUX" "$tmp" || true

    if [[ $mode == show ]]; then
        say ""
        say "dry run; pass --apply to write it (or --remove to strip the arguments)"
        return
    fi
    require_root "boot-params --$mode"
    local backup
    backup="$EXTLINUX.mcs-backup-$(date +%Y%m%d-%H%M%S)"
    cp -p "$EXTLINUX" "$backup"
    cat "$tmp" > "$EXTLINUX"
    say ""
    say "wrote $EXTLINUX (backup: $backup); reboot for it to take effect"
}

# ---------------------------------------------------------- check-tools ----

# A perf binary that runs on this kernel. Ubuntu's /usr/bin/perf is a wrapper
# that only looks for /usr/lib/linux-tools/$(uname -r)/perf, and no package
# exists for NVIDIA's L4T kernel; a perf from any linux-tools-*-nvidia-tegra
# package of the same kernel series works (the perf_event ABI is stable).
find_perf() {
    if command -v perf >/dev/null && perf --version >/dev/null 2>&1; then
        command -v perf
        return
    fi
    local p
    for p in $(ls -d /usr/lib/linux-tools/*/perf 2>/dev/null | sort -V -r); do
        "$p" --version >/dev/null 2>&1 && { echo "$p"; return; }
    done
    return 1
}

cmd_check_tools() {
    FAILS=0; WARNS=0
    local t perf
    if perf=$(find_perf); then
        pass "perf: $perf ($("$perf" --version))"
        [[ $perf == /usr/lib/linux-tools/* ]] && \
            warn "the 'perf' wrapper has no build for kernel $(uname -r); call $perf directly"
        if "$perf" stat -e cycles -- true >/dev/null 2>&1; then
            pass "perf can count cycles"
        else
            fail "perf stat failed (perf_event_paranoid $(cat /proc/sys/kernel/perf_event_paranoid))"
        fi
    else
        fail "no working perf (install linux-tools-<version>-nvidia-tegra)"
    fi
    for t in nsys ncu tegrastats; do
        if command -v "$t" >/dev/null; then
            pass "$t: $(command -v "$t")"
        else
            fail "$t not found on PATH"
        fi
    done
    local pmu
    for pmu in armv8_cortex_a78 arm_dsu_0 arm_dsu_1 arm_dsu_2 scf_pmu; do
        [[ -d /sys/bus/event_source/devices/$pmu ]] && pass "PMU $pmu present" || warn "PMU $pmu missing"
    done
    if id -nG | tr ' ' '\n' | grep -qx video; then
        pass "$(id -un) is in group video (needed for /dev/nvmap outside containers)"
    else
        warn "$(id -un) is not in group video: CUDA and nsys fail outside containers (NvRmMemInitNvmap)"
    fi
    say ""
    say "check-tools: $FAILS missing, $WARNS warnings"
    [[ $FAILS -eq 0 ]]
}

# ----------------------------------------------------------------- main ----

[[ -d $EMC_DEVFREQ && -d $GPU_DEVFREQ ]] || die "not a Jetson AGX Orin (missing $EMC_DEVFREQ or $GPU_DEVFREQ)"

cmd="${1:-}"
[[ $# -gt 0 ]] && shift
case "$cmd" in
    apply)       cmd_apply "$@" ;;
    restore)     cmd_restore ;;
    verify)      cmd_verify "$@" ;;
    snapshot)    cmd_snapshot "$@" ;;
    list-emc)    cmd_list_emc ;;
    boot-params) cmd_boot_params "$@" ;;
    check-tools) cmd_check_tools ;;
    -h|--help|"") usage ;;
    *) usage >&2; exit 2 ;;
esac
