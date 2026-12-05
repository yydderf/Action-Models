#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["msgpack>=1.0", "websockets>=13", "pyzmq>=25"]
# ///
"""Replay recorded RoboLab policy requests against a local VLA server.

Reads the recordings produced on the sim host (see
../robolab-recording/SIM_HOST_INSTRUCTIONS.md) and sends the recorded request
bytes, unchanged, to the policy server on this Orin. It records how long each
call takes, so the server can be measured with no simulator in the loop.

  replay.py info recordings/pi05
  replay.py stub recordings/pi05  --cpus 8          # stand-in server, no model
  replay.py run  recordings/pi05  --rate 2 --duration 600 --out runs/<id>/replay
  replay.py run  recordings/gr00t --rate auto --loops 3 --out runs/<id>/replay

All recorded episodes are loaded into RAM before the first send, so nothing is
read from disk during a measurement. Results are kept in memory and written at
the end (or on Ctrl-C). Timestamps are time.monotonic_ns() (CLOCK_MONOTONIC),
the same clock as `perf record -k CLOCK_MONOTONIC` and tegrastats post-processing.

The GR00T `kill` endpoint is never sent: the recording is refused at load time
if it contains one, and the sender checks again before every call.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import socket
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import msgpack

TRANSPORT_OPENPI = "openpi-websocket-msgpack_numpy"
TRANSPORT_GR00T = "gr00t-zmq-msgpack"
DEFAULT_PORT = {TRANSPORT_OPENPI: 8000, TRANSPORT_GR00T: 5555}
DEFAULT_KINDS = {TRANSPORT_OPENPI: ["infer"], TRANSPORT_GR00T: ["get_action", "reset"]}
FORBIDDEN_KINDS = {"kill"}
FRAME_KEYS = {"i": int, "kind": str, "step": int, "t_send_ns": int, "t_recv_ns": int,
              "request": bytes, "response": bytes}


def die(msg: str) -> None:
    print(f"replay: error: {msg}", file=sys.stderr)
    sys.exit(2)


def warn(msg: str) -> None:
    print(f"replay: warning: {msg}", file=sys.stderr)


# --------------------------------------------------------------------------- structure

def _get(d: dict, key: str) -> Any:
    return d.get(key, d.get(key.encode()))


def summarize(obj: Any) -> Any:
    """Describe a decoded message without numpy: arrays become 'dtype[shape]'.

    Understands openpi's msgpack_numpy ({__ndarray__, dtype, shape}), msgpack-numpy
    as used by GR00T ({nd, type, shape}) and GR00T's npy envelope.
    """
    if isinstance(obj, dict):
        if _get(obj, "__ndarray__"):
            return f"{_s(_get(obj, 'dtype'))}{list(_get(obj, 'shape'))}"
        if _get(obj, "__npgeneric__"):
            return f"{_s(_get(obj, 'dtype'))}()"
        if _get(obj, "nd") is not None and _get(obj, "shape") is not None:
            return f"{_s(_get(obj, 'type'))}{list(_get(obj, 'shape'))}"
        if _get(obj, "__ndarray_class__"):
            return "npy"
        return {_s(k): summarize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if len(obj) > 8:
            return f"list[{len(obj)}]"
        return [summarize(v) for v in obj]
    if isinstance(obj, (bytes, bytearray)):
        return f"bytes[{len(obj)}]"
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    return type(obj).__name__  # numbers vary from call to call


def _s(x: Any) -> str:
    return x.decode() if isinstance(x, (bytes, bytearray)) else str(x)


def decode(b: bytes) -> Any:
    return msgpack.unpackb(b, raw=False, strict_map_key=False)


def response_structure(b: bytes) -> Any:
    """Structure of a response, ignoring values that change from call to call."""
    s = summarize(decode(b))
    if isinstance(s, dict):
        s.pop("server_timing", None)  # openpi adds per-call timings
    return s


# --------------------------------------------------------------------------- loading

@dataclass
class Call:
    episode: str
    i: int
    kind: str
    step: int
    request: bytes
    response: bytes
    rec_latency_ns: int


@dataclass
class Recording:
    path: Path
    vla: str
    transport: str
    session: dict
    manifest: list[dict]
    calls: list[Call] = field(default_factory=list)


def load(path: Path, kinds: list[str] | None, episodes: list[str] | None) -> Recording:
    manifest_path = path / "manifest.jsonl"
    if not manifest_path.is_file():
        die(f"{manifest_path} not found (pass the per-VLA directory, e.g. recordings/pi05)")
    manifest = [json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()]
    if not manifest:
        die(f"{manifest_path} is empty")
    session = json.loads((path / "session.json").read_text()) if (path / "session.json").is_file() else {}

    transports = {m.get("transport") for m in manifest}
    if len(transports) != 1 or None in transports:
        die(f"expected one transport in the manifest, found {sorted(map(str, transports))}")
    transport = transports.pop()
    if transport not in DEFAULT_PORT:
        die(f"unknown transport {transport!r}")
    vla = manifest[0].get("vla") or session.get("vla") or path.name

    if episodes:
        wanted = set(episodes)
        manifest = [m for m in manifest if m["episode_id"] in wanted or m.get("task") in wanted]
        if not manifest:
            die("no episode matches --episodes")

    keep = set(kinds or DEFAULT_KINDS[transport])
    bad = keep & FORBIDDEN_KINDS
    if bad:
        die(f"refusing to replay {sorted(bad)}")

    rec = Recording(path, vla, transport, session, manifest)
    for m in manifest:
        ep_file = path / "episodes" / f"{m['episode_id']}.msgpack"
        if not ep_file.is_file():
            die(f"{ep_file} is listed in the manifest but missing")
        n = 0
        with ep_file.open("rb") as f:
            for frame in msgpack.Unpacker(f, raw=False, max_buffer_size=0):
                for k, t in FRAME_KEYS.items():
                    if not isinstance(frame.get(k), t):
                        die(f"{ep_file}: frame {n} has a bad or missing {k!r}")
                if frame["i"] != n:
                    die(f"{ep_file}: frame {n} has i={frame['i']}")
                n += 1
                kind = frame["kind"]
                if transport == TRANSPORT_GR00T:
                    # Trust the bytes, not the label, for the kill check.
                    endpoint = decode(frame["request"]).get("endpoint", "get_action")
                    if endpoint != kind:
                        die(f"{ep_file}: frame {frame['i']} labelled {kind!r} but requests {endpoint!r}")
                    if endpoint in FORBIDDEN_KINDS:
                        die(f"{ep_file}: frame {frame['i']} is a {endpoint!r} request; refusing this recording")
                    if b"api_token" in frame["request"] and "api_token" in decode(frame["request"]):
                        die(f"{ep_file}: requests carry an api_token; re-record without one")
                if kind in keep:
                    rec.calls.append(Call(m["episode_id"], frame["i"], kind, frame["step"],
                                          frame["request"], frame["response"],
                                          frame["t_recv_ns"] - frame["t_send_ns"]))
        if n != m.get("n_calls", n):
            die(f"{ep_file}: {n} frames but the manifest says n_calls={m['n_calls']}")
    if not rec.calls:
        die(f"no calls of kind {sorted(keep)} in the recording")
    return rec


# --------------------------------------------------------------------------- transports

class OpenpiClient:
    def __init__(self, host: str, port: int, timeout: float):
        import warnings
        import websockets.sync.client as wsc
        # websockets >= 15 wants connect() as a context manager; the plain form still works.
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=__name__)
        self.timeout = timeout
        self.ws = wsc.connect(f"ws://{host}:{port}", compression=None, max_size=None,
                              open_timeout=timeout)
        self.metadata = decode(self.ws.recv(timeout=timeout))

    def call(self, kind: str, request: bytes) -> bytes:
        self.ws.send(request)
        resp = self.ws.recv(timeout=self.timeout)
        if isinstance(resp, str):
            raise RuntimeError(f"server error: {resp.strip().splitlines()[-1] if resp.strip() else resp}")
        return resp

    def close(self) -> None:
        self.ws.close()


class Gr00tClient:
    def __init__(self, host: str, port: int, timeout: float):
        import zmq
        self.zmq = zmq
        self.ctx = zmq.Context()
        self.addr = f"tcp://{host}:{port}"
        self.timeout_ms = int(timeout * 1000)
        self._socket()
        ping = msgpack.packb({"endpoint": "ping"})
        self.metadata = decode(self.call("ping", ping))

    def _socket(self) -> None:
        self.sock = self.ctx.socket(self.zmq.REQ)
        self.sock.setsockopt(self.zmq.RCVTIMEO, self.timeout_ms)
        self.sock.setsockopt(self.zmq.SNDTIMEO, self.timeout_ms)
        self.sock.setsockopt(self.zmq.LINGER, 0)
        self.sock.connect(self.addr)

    def call(self, kind: str, request: bytes) -> bytes:
        if kind in FORBIDDEN_KINDS:  # second guard; load() already refuses these
            raise RuntimeError(f"refusing to send {kind!r}")
        try:
            self.sock.send(request)
            return self.sock.recv()
        except self.zmq.error.Again:
            self.sock.close()  # a REQ socket is stuck after a timeout
            self._socket()
            raise TimeoutError(f"no reply within {self.timeout_ms} ms")

    def close(self) -> None:
        self.sock.close()
        self.ctx.term()


def server_error(transport: str, resp: bytes) -> str | None:
    if transport != TRANSPORT_GR00T:
        return None
    if resp == b"ERROR":
        return "server replied ERROR"
    try:
        d = decode(resp)
    except Exception as e:  # noqa: BLE001
        return f"undecodable reply: {e}"
    return f"server error: {d['error']}" if isinstance(d, dict) and "error" in d else None


def server_infer_ms(transport: str, resp: bytes) -> float | None:
    if transport != TRANSPORT_OPENPI:
        return None
    try:
        t = decode(resp).get("server_timing") or {}
        return float(t["infer_ms"]) if "infer_ms" in t else None
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- run

def parse_cpus(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        cpus.update(range(int(a), int(b or a) + 1))
    return cpus


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))]


def stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": statistics.fmean(xs), "p50": pct(xs, 50), "p90": pct(xs, 90),
            "p99": pct(xs, 99), "max": max(xs), "min": min(xs)}


class Stop(Exception):
    pass


def cmd_run(a: argparse.Namespace) -> int:
    if a.cpus:
        os.sched_setaffinity(0, parse_cpus(a.cpus))
    kinds = a.kinds.split(",") if a.kinds else None
    rec = load(Path(a.recording), kinds, a.episodes.split(",") if a.episodes else None)
    period_kinds = set(kinds or DEFAULT_KINDS[rec.transport]) - {"reset"}

    rate = a.rate
    if rate == "auto":
        horizons = {m.get("open_loop_horizon") for m in rec.manifest}
        if len(horizons) != 1 or not isinstance(next(iter(horizons)), int):
            die(f"--rate auto needs one integer open_loop_horizon in the manifest, found {horizons}")
        rate = a.control_hz / horizons.pop()
    rate = float(rate)
    period_ns = int(1e9 / rate) if rate > 0 else 0

    host, _, port = (a.server or "127.0.0.1").partition(":")
    port = int(port or DEFAULT_PORT[rec.transport])
    client_cls = OpenpiClient if rec.transport == TRANSPORT_OPENPI else Gr00tClient
    try:
        client = client_cls(host, port, a.timeout)
    except Exception as e:  # noqa: BLE001
        die(f"cannot reach the {rec.vla} server at {host}:{port}: {e}")

    rec_meta = rec.session.get("server_metadata")
    if rec.transport == TRANSPORT_OPENPI and rec_meta is not None and rec_meta != client.metadata:
        warn("server metadata differs from the recording's session.json; is this the same policy config?")

    n_eps = len(rec.manifest)
    print(f"replay: {rec.vla} ({rec.transport}) at {host}:{port}: {len(rec.calls)} calls from "
          f"{n_eps} episodes loaded, "
          f"{sum(len(c.request) for c in rec.calls) / 1e6:.1f} MB of requests", file=sys.stderr)
    print(f"replay: rate {'back-to-back' if not period_ns else f'{rate:.3f} Hz'}, "
          f"warmup {a.warmup} calls, "
          f"{f'{a.duration:g} s' if a.duration else f'{a.loops} loop(s)'}", file=sys.stderr)

    rows: list[dict] = []
    stopping = False

    def on_signal(signum, frame):  # noqa: ARG001
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    wall_start = time.time()
    t0 = time.monotonic_ns()
    next_tick = None  # set by the first paced call
    deadline = t0 + int(a.duration * 1e9) if a.duration else None
    n_sent = 0
    loop = 0
    try:
        while not stopping:
            if a.duration is None and loop >= a.loops:
                break
            for c in rec.calls:
                if stopping or (deadline and time.monotonic_ns() >= deadline):
                    raise Stop
                paced = period_ns and c.kind in period_kinds
                missed = 0
                sched = time.monotonic_ns()
                if paced:
                    now = sched
                    if next_tick is None:
                        next_tick = now
                    if now > next_tick:  # overrun: drop missed ticks, like a fixed-rate controller
                        missed = (now - next_tick) // period_ns
                        if a.overrun == "skip":
                            next_tick += missed * period_ns
                            if next_tick < now:
                                next_tick += period_ns
                                missed += 1
                    sched = next_tick
                    while (now := time.monotonic_ns()) < sched:
                        rem = sched - now
                        if rem > 2_000_000:
                            time.sleep((rem - 1_000_000) / 1e9)  # sleep, then spin the last ms
                    next_tick = sched + period_ns
                err = None
                resp = b""
                t_send = time.monotonic_ns()
                try:
                    resp = client.call(c.kind, c.request)
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {e}"
                t_recv = time.monotonic_ns()
                n_sent += 1
                if err is None:
                    err = server_error(rec.transport, resp)
                if err is None and loop == 0 and a.check_responses:
                    try:
                        got, want = response_structure(resp), response_structure(c.response)
                        if got != want:
                            err = f"response structure differs: got {got}, recorded {want}"
                    except Exception as e:  # noqa: BLE001
                        err = f"undecodable response: {e}"
                rows.append({
                    "loop": loop, "episode_id": c.episode, "i": c.i, "kind": c.kind, "step": c.step,
                    "sched_ns": sched if paced else "", "t_send_ns": t_send, "t_recv_ns": t_recv,
                    "latency_ms": (t_recv - t_send) / 1e6,
                    "late_ms": (t_send - sched) / 1e6 if paced else "",
                    "missed_ticks": missed if paced else "",
                    "server_infer_ms": (server_infer_ms(rec.transport, resp) if not err else None) or "",
                    "recorded_latency_ms": c.rec_latency_ns / 1e6,
                    "req_bytes": len(c.request), "resp_bytes": len(resp),
                    "warmup": n_sent <= a.warmup, "error": err or "",
                })
                if err:
                    warn(f"{c.episode} call {c.i}: {err}")
                    if a.max_errors and sum(1 for r in rows if r["error"]) >= a.max_errors:
                        warn(f"stopping after {a.max_errors} errors")
                        raise Stop
            loop += 1
    except Stop:
        pass
    t_end = time.monotonic_ns()
    client.close()

    summary = summarize_run(rec, rows, rate, a, host, port, wall_start, t0, t_end, loop)
    print_summary(summary)
    if a.out:
        write_results(Path(a.out), rows, summary, client.metadata)
        write_jobs(Path(a.out), rows, rec, a.control_hz, period_ns)
    return 1 if summary["errors"] else 0


def summarize_run(rec, rows, rate, a, host, port, wall_start, t0, t_end, loops) -> dict:
    meas = [r for r in rows if not r["warmup"] and not r["error"]]
    by_kind = {}
    for kind in sorted({r["kind"] for r in meas}):
        rs = [r for r in meas if r["kind"] == kind]
        by_kind[kind] = {
            "latency_ms": stats([r["latency_ms"] for r in rs]),
            "server_infer_ms": stats([r["server_infer_ms"] for r in rs if r["server_infer_ms"] != ""]),
            "late_ms": stats([r["late_ms"] for r in rs if r["late_ms"] != ""]),
            "missed_ticks": sum(r["missed_ticks"] or 0 for r in rs),
        }
    paced = [r for r in meas if r["sched_ns"] != ""]
    span_s = (paced[-1]["t_send_ns"] - paced[0]["t_send_ns"]) / 1e9 if len(paced) > 1 else 0
    return {
        "vla": rec.vla, "transport": rec.transport, "recording": str(rec.path.resolve()),
        "server": f"{host}:{port}", "target_rate_hz": rate or None,
        "achieved_rate_hz": (len(paced) - 1) / span_s if span_s else None,
        "overrun": a.overrun, "warmup_calls": a.warmup, "loops_completed": loops,
        "episodes": [m["episode_id"] for m in rec.manifest],
        "calls_sent": len(rows), "calls_measured": len(meas),
        "errors": sum(1 for r in rows if r["error"]),
        "by_kind": by_kind,
        "clock": "CLOCK_MONOTONIC (time.monotonic_ns)",
        "t_start_ns": t0, "t_end_ns": t_end,
        "wall_start": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(wall_start)),
        "cpus": sorted(os.sched_getaffinity(0)), "hostname": socket.gethostname(),
        "argv": sys.argv,
    }


def print_summary(s: dict) -> None:
    print(f"\n{s['vla']}: {s['calls_measured']} measured calls "
          f"({s['calls_sent']} sent, {s['errors']} errors, {s['loops_completed']} full loops)")
    if s["target_rate_hz"]:
        ach = s["achieved_rate_hz"]
        print(f"rate: target {s['target_rate_hz']:.3f} Hz, achieved "
              f"{f'{ach:.3f} Hz' if ach else 'n/a'}")
    for kind, k in s["by_kind"].items():
        lat = k["latency_ms"]
        line = (f"  {kind:<11} n={lat['n']:<5} latency ms  p50 {lat['p50']:8.2f}  p90 {lat['p90']:8.2f}  "
                f"p99 {lat['p99']:8.2f}  max {lat['max']:8.2f}")
        if k["server_infer_ms"].get("n"):
            line += f"   server infer p50 {k['server_infer_ms']['p50']:.2f}"
        if k["late_ms"].get("n"):
            line += f"   missed ticks {k['missed_ticks']}"
        print(line)


def write_jobs(out: Path, rows: list[dict], rec: Recording, control_hz: float, period_ns: int) -> None:
    """jobs.csv in the format every workload writes (workloads/common/jobs.h).

    Release is the scheduled send time when paced, else the actual send (back-to-back). The
    deadline is the action chunk's execution time: open_loop_horizon / control_hz after release,
    since the next chunk must arrive before the robot runs out of actions. Each missed tick is a
    dropped release. Errors count as misses. reset calls are not jobs.
    """
    horizon = {m["episode_id"]: m.get("open_loop_horizon") for m in rec.manifest}
    lines = ["workload,job_id,t_release,t_start,t_end,deadline,missed,dropped"]
    job = 0
    for r in rows:
        if r["kind"] == "reset":
            continue
        h = horizon.get(r["episode_id"])
        chunk_ns = int(h / control_hz * 1e9) if isinstance(h, int) and h > 0 else 0
        rel = r["sched_ns"] if r["sched_ns"] != "" else r["t_send_ns"]
        for k in range(int(r["missed_ticks"] or 0), 0, -1):  # releases skipped before this one
            d_rel = rel - k * period_ns
            lines.append(f"{rec.vla},{job},{d_rel},0,0,{d_rel + chunk_ns},1,1")
            job += 1
        dl = rel + chunk_ns if chunk_ns else 0
        missed = int(bool(r["error"]) or (dl and r["t_recv_ns"] > dl))
        lines.append(f"{rec.vla},{job},{rel},{r['t_send_ns']},{r['t_recv_ns']},{dl},{missed},0")
        job += 1
    (out / "jobs.csv").write_text("\n".join(lines) + "\n")


def write_results(out: Path, rows: list[dict], summary: dict, metadata: Any) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fields = ["loop", "episode_id", "i", "kind", "step", "sched_ns", "t_send_ns", "t_recv_ns",
              "latency_ms", "late_ms", "missed_ticks", "server_infer_ms", "recorded_latency_ms",
              "req_bytes", "resp_bytes", "warmup", "error"]
    with (out / "calls.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = dict(summary, server_metadata=summarize(metadata))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(f"wrote {out}/calls.csv and {out}/summary.json", file=sys.stderr)


# --------------------------------------------------------------------------- info

def cmd_info(a: argparse.Namespace) -> int:
    path = Path(a.recording)
    rec = load(path, sorted(recorded_kinds(path)), None)
    print(f"{rec.vla}: {rec.transport}, recorded against {rec.manifest[0].get('server')}")
    if rec.session:
        print(f"  robolab {rec.session.get('robolab_commit', '?')[:12]}"
              f"{' (dirty)' if rec.session.get('robolab_dirty') else ''}, "
              f"recorded on {rec.session.get('hostname', '?')}")
    horizons = sorted({str(m.get('open_loop_horizon')) for m in rec.manifest})
    print(f"  open_loop_horizon: {', '.join(horizons)}")
    print(f"  {'episode':<48} {'ok':<3} {'calls':>5} {'steps':>6}  kinds")
    for m in rec.manifest:
        cs = [c for c in rec.calls if c.episode == m["episode_id"]]
        kinds = {}
        for c in cs:
            kinds[c.kind] = kinds.get(c.kind, 0) + 1
        print(f"  {m['episode_id']:<48} {'y' if m.get('success') else 'n':<3} {len(cs):>5} "
              f"{m.get('n_steps', '?'):>6}  {', '.join(f'{k}={v}' for k, v in kinds.items())}")
    main_kind = DEFAULT_KINDS[rec.transport][0]
    first = next(c for c in rec.calls if c.kind == main_kind)
    print(f"\n  request  {len(first.request) / 1e3:.0f} kB: {json.dumps(summarize(decode(first.request)))}")
    print(f"  response {len(first.response) / 1e3:.0f} kB: {json.dumps(summarize(decode(first.response)))}")
    lat = [c.rec_latency_ns / 1e6 for c in rec.calls if c.kind == main_kind]
    print(f"\n  recorded {main_kind} latency (sim host to Orin, with network): "
          f"p50 {pct(lat, 50):.1f} ms, p99 {pct(lat, 99):.1f} ms")
    return 0


def recorded_kinds(path: Path) -> set[str]:
    kinds: set[str] = set()
    for f in sorted((path / "episodes").glob("*.msgpack")):
        with f.open("rb") as fh:
            for frame in msgpack.Unpacker(fh, raw=False, max_buffer_size=0):
                kinds.add(frame.get("kind"))
    return (kinds - FORBIDDEN_KINDS - {None}) or {"infer"}


# --------------------------------------------------------------------------- stub

def cmd_stub(a: argparse.Namespace) -> int:
    """Stand in for the policy server: answer each request with its recorded reply, no model."""
    if a.cpus:
        os.sched_setaffinity(0, parse_cpus(a.cpus))
    path = Path(a.recording)
    rec = load(path, sorted(recorded_kinds(path)), None)
    # Exact request bytes -> recorded reply. Identical requests (e.g. GR00T resets) share a reply.
    replies: dict[bytes, tuple[bytes, int]] = {}
    for c in rec.calls:
        replies.setdefault(c.request, (c.response, c.rec_latency_ns))
    main_kind = DEFAULT_KINDS[rec.transport][0]
    fallback = next(c for c in rec.calls if c.kind == main_kind)
    fallback = (fallback.response, fallback.rec_latency_ns)
    port = a.port or DEFAULT_PORT[rec.transport]
    counts = {"served": 0, "unmatched": 0}

    def reply_for(req: bytes) -> bytes:
        hit = replies.get(req)
        if hit is None:
            counts["unmatched"] += 1
            hit = fallback
        counts["served"] += 1
        resp, rec_ns = hit
        delay = rec_ns / 1e9 if a.delay == "recorded" else float(a.delay)
        if delay > 0:
            time.sleep(delay)
        return resp

    print(f"stub: {rec.vla} ({rec.transport}) on {a.host}:{port}, {len(replies)} distinct requests "
          f"from {len(rec.manifest)} episodes, delay {a.delay}; no model is loaded. Ctrl-C to stop.",
          file=sys.stderr)
    try:
        if rec.transport == TRANSPORT_OPENPI:
            from websockets.sync.server import serve
            meta = msgpack.packb(rec.session.get("server_metadata") or {})

            def handler(ws):
                ws.send(meta)
                for req in ws:
                    if isinstance(req, str):
                        req = req.encode()
                    ws.send(reply_for(req))

            with serve(handler, a.host, port, compression=None, max_size=None) as server:
                server.serve_forever()
        else:
            import zmq
            sock = zmq.Context().socket(zmq.REP)
            sock.bind(f"tcp://{a.host}:{port}")
            ping = msgpack.packb({"status": "ok", "message": "Server is running"})
            kill = msgpack.packb({"error": "stub: kill is not supported"})
            while True:
                req = sock.recv()
                resp = replies.get(req)
                if resp is None and len(req) < 4096:  # small control messages
                    endpoint = decode(req).get("endpoint")
                    if endpoint in ("ping", "kill"):
                        sock.send(ping if endpoint == "ping" else kill)
                        continue
                sock.send(reply_for(req))
    except KeyboardInterrupt:
        pass
    print(f"\nstub: served {counts['served']} requests, {counts['unmatched']} not in the recording "
          f"(answered with the first recorded {main_kind} reply)", file=sys.stderr)
    return 0


# --------------------------------------------------------------------------- main

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("info", help="validate a recording and describe it (no network)")
    i.add_argument("recording", help="per-VLA recording directory, e.g. recordings/pi05")
    i.set_defaults(func=cmd_info)

    st = sub.add_parser("stub", help="stand-in policy server that answers with recorded replies (no model)")
    st.add_argument("recording", help="per-VLA recording directory, e.g. recordings/pi05")
    st.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
    st.add_argument("--port", type=int, help="default 8000 for openpi, 5555 for GR00T")
    st.add_argument("--delay", default="0",
                    help="seconds to wait before each reply, or 'recorded' for each call's recorded latency (default 0)")
    st.add_argument("--cpus", help="pin the stub to these CPUs, e.g. 8 (keep it off the cluster being measured)")
    st.set_defaults(func=cmd_stub)

    r = sub.add_parser("run", help="replay a recording against a policy server")
    r.add_argument("recording", help="per-VLA recording directory, e.g. recordings/pi05")
    r.add_argument("--server", help="host[:port] (default 127.0.0.1, port 8000 openpi / 5555 GR00T)")
    r.add_argument("--rate", default="0",
                   help="policy calls per second; 0 = back-to-back (default); "
                        "'auto' = --control-hz / open_loop_horizon from the manifest")
    r.add_argument("--control-hz", type=float, default=15.0, help="control rate for --rate auto (DROID: 15)")
    r.add_argument("--overrun", choices=["skip", "catchup"], default="skip",
                   help="after a late reply: skip the missed ticks (default) or send immediately until back on schedule")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--loops", type=int, default=1, help="passes over all episodes (default 1)")
    g.add_argument("--duration", type=float, help="run for this many seconds, looping the episodes")
    r.add_argument("--warmup", type=int, default=10, help="first N calls are excluded from the stats (default 10)")
    r.add_argument("--kinds", help="comma-separated call kinds to replay "
                                   "(default: infer for openpi; get_action,reset for GR00T)")
    r.add_argument("--episodes", help="comma-separated episode ids or task names (default: all)")
    r.add_argument("--timeout", type=float, default=30.0, help="per-call timeout in seconds (default 30)")
    r.add_argument("--max-errors", type=int, default=20, help="stop after this many errors; 0 = never (default 20)")
    r.add_argument("--no-check-responses", dest="check_responses", action="store_false",
                   help="skip comparing response keys/shapes with the recording during the first loop")
    r.add_argument("--cpus", help="pin this process to these CPUs, e.g. 0-3")
    r.add_argument("--out", help="directory for calls.csv and summary.json")
    r.set_defaults(func=cmd_run)

    a = p.parse_args()
    if a.cmd == "stub" and a.delay != "recorded":
        try:
            if float(a.delay) < 0:
                raise ValueError
        except ValueError:
            die("--delay must be a non-negative number or 'recorded'")
    if a.cmd == "run" and a.rate != "auto":
        try:
            if float(a.rate) < 0:
                raise ValueError
        except ValueError:
            die("--rate must be a non-negative number or 'auto'")
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
