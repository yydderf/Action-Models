#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["msgpack>=1.0"]
# ///
"""Back-to-back SmolVLM-256M requests to llama-server: the LiteVLA-Edge replication workload.

Each job sends one camera frame plus an instruction and asks for at most --max-tokens tokens
(LiteVLA-Edge: SmolVLM-256M Q4_K_M, n_ctx 512, <= 12 tokens, 150 ms deadline). Frames are the
exterior camera images from a RoboLab recording (openpi format), PNG-encoded once at start-up,
so the client does no image work during a run. The prompt cache is off, so every request
encodes its image again, as a new camera frame would.

Writes jobs.csv in the shared format (workloads/common/jobs.h), with release = send time since
requests are back to back, and timings.csv with llama-server's own prompt/decode times.

  smolvlm_client.py --recording ../robolab-recordings-20261205/pi05 --duration 180 --cpus 3 --out runs/x/smolvlm
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import signal
import statistics
import struct
import sys
import time
import zlib
from pathlib import Path

import msgpack

PROMPT = "What should the robot do next? Answer with a short action."


def png(rgb: bytes, w: int, h: int) -> bytes:
    """Minimal PNG encoder (8-bit RGB), so no imaging library is needed."""
    raw = b"".join(b"\x00" + rgb[y * w * 3:(y + 1) * w * 3] for y in range(h))

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def load_frames(rec: Path, key: str, limit: int) -> list[tuple[str, str]]:
    """(prompt, PNG data URI) pairs from an openpi recording's requests."""
    frames = []
    manifest = [json.loads(l) for l in (rec / "manifest.jsonl").read_text().splitlines() if l.strip()]
    for m in manifest:
        with (rec / "episodes" / f"{m['episode_id']}.msgpack").open("rb") as f:
            for frame in msgpack.Unpacker(f, raw=False, max_buffer_size=0):
                obs = msgpack.unpackb(frame["request"], raw=False, strict_map_key=False)
                arr = obs.get(key)
                if not isinstance(arr, dict) or not arr.get(b"__ndarray__"):
                    sys.exit(f"smolvlm: {key!r} is not an ndarray in {m['episode_id']}")
                h, w, c = arr[b"shape"]
                if c != 3 or arr[b"dtype"] not in ("|u1", b"|u1"):
                    sys.exit(f"smolvlm: expected HxWx3 uint8 for {key!r}, got {arr[b'shape']} {arr[b'dtype']}")
                uri = "data:image/png;base64," + base64.b64encode(png(arr[b"data"], w, h)).decode()
                frames.append((obs.get("prompt") or PROMPT, uri))
                if limit and len(frames) >= limit:
                    return frames
    return frames


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recording", required=True, help="openpi recording directory (e.g. .../pi05)")
    p.add_argument("--image-key", default="observation/exterior_image_1_left")
    p.add_argument("--frames", type=int, default=200, help="distinct frames to cycle through (default 200)")
    p.add_argument("--server", default="127.0.0.1:8080")
    p.add_argument("--max-tokens", type=int, default=12)
    p.add_argument("--deadline-ms", type=float, default=150.0)
    p.add_argument("--duration", type=float, default=60.0)
    p.add_argument("--warmup", type=int, default=10, help="requests sent before the run, not logged")
    p.add_argument("--cpus", help="pin the client, e.g. 3")
    p.add_argument("--out", help="directory for jobs.csv and timings.csv")
    a = p.parse_args()
    if a.cpus:
        cpus = set()
        for part in a.cpus.split(","):
            lo, _, hi = part.partition("-")
            cpus.update(range(int(lo), int(hi or lo) + 1))
        os.sched_setaffinity(0, cpus)

    frames = load_frames(Path(a.recording), a.image_key, a.frames)
    if not frames:
        sys.exit("smolvlm: no frames")
    host, _, port = a.server.partition(":")
    conn = http.client.HTTPConnection(host, int(port or 8080), timeout=30)
    bodies = []
    for prompt, uri in frames:
        bodies.append(json.dumps({
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": f"Task: {prompt}. {PROMPT}"}]}],
            "max_tokens": a.max_tokens, "temperature": 0, "cache_prompt": False, "stream": False,
        }).encode())

    def call(body: bytes) -> dict:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {data[:200]!r}")
        return json.loads(data)

    print(f"smolvlm: {len(frames)} frames from {a.recording}, server {a.server}, "
          f"max {a.max_tokens} tokens, deadline {a.deadline_ms:g} ms", file=sys.stderr)
    first = call(bodies[0])
    print(f"smolvlm: sample answer: {first['choices'][0]['message']['content']!r}", file=sys.stderr)
    for i in range(a.warmup):
        call(bodies[i % len(bodies)])

    stop = False

    def on_signal(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    jobs, timings = [], []
    dl = int(a.deadline_ms * 1e6)
    end_at = time.monotonic_ns() + int(a.duration * 1e9)
    i = 0
    while not stop and time.monotonic_ns() < end_at:
        t0 = time.monotonic_ns()
        err = ""
        try:
            resp = call(bodies[i % len(bodies)])
        except Exception as e:  # noqa: BLE001
            err, resp = str(e), {}
            conn.close()
        t1 = time.monotonic_ns()
        jobs.append((i, t0, t0, t1, t0 + dl, int(bool(err) or t1 > t0 + dl)))
        t = resp.get("timings", {})
        timings.append((i, t.get("prompt_n"), t.get("prompt_ms"), t.get("predicted_n"), t.get("predicted_ms"), err))
        i += 1

    rt = sorted((j[3] - j[1]) / 1e6 for j in jobs)
    if rt:
        pct = lambda q: rt[min(len(rt) - 1, int(q / 100 * len(rt)))]  # noqa: E731
        print(f"smolvlm: {len(rt)} requests, ms p50 {pct(50):.1f} p99 {pct(99):.1f} max {rt[-1]:.1f}, "
              f"std {statistics.pstdev(rt):.2f}, missed {sum(j[5] for j in jobs)}", file=sys.stderr)
        pm = [x[2] for x in timings if x[2]]
        dm = [x[4] for x in timings if x[4]]
        if pm and dm:
            print(f"smolvlm: server prompt (image + text) p50 {statistics.median(pm):.1f} ms, "
                  f"decode p50 {statistics.median(dm):.1f} ms", file=sys.stderr)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "jobs.csv").open("w") as f:
            f.write("workload,job_id,t_release,t_start,t_end,deadline,missed,dropped\n")
            for j in jobs:
                f.write(f"smolvlm,{j[0]},{j[1]},{j[2]},{j[3]},{j[4]},{j[5]},0\n")
        with (out / "timings.csv").open("w") as f:
            f.write("job_id,prompt_n,prompt_ms,predicted_n,predicted_ms,error\n")
            for t in timings:
                f.write(",".join("" if v is None else str(v) for v in t) + "\n")
        print(f"smolvlm: wrote {out}/jobs.csv and timings.csv", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
