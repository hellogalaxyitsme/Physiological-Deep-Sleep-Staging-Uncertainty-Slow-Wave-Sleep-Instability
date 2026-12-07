#!/usr/bin/env python3
"""Resumable 12-thread HTTP Range downloader for DOD-O (Zenodo 15900394).

Writes directly into a single pre-allocated output file with per-chunk JSON checkpointing
so zero temp files are created and any network blip resumes cleanly. Verifies official MD5.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/15900394/files/dodo.zip/content"
EXPECTED_SIZE = 36184521821
EXPECTED_MD5 = "2908a04396c95705d14b594ff21478b3"
CHUNK_SIZE = 32 * 1024 * 1024  # 32 MiB per resumable chunk (~1,080 chunks)
WORKERS = 12

OUT_PATH = Path("data/downloads/dodo.zip")
STATE_PATH = Path("data/downloads/dodo_download_state.json")

file_lock = threading.Lock()
state_lock = threading.Lock()


def load_done() -> set[int]:
    if STATE_PATH.exists():
        try:
            return set(json.loads(STATE_PATH.read_text()).get("done", []))
        except Exception:
            return set()
    return set()


def save_done(done: set[int]) -> None:
    STATE_PATH.write_text(json.dumps({"done": sorted(done), "total_chunks": (EXPECTED_SIZE + CHUNK_SIZE - 1) // CHUNK_SIZE}))


def download_chunk(idx: int, fh, done: set[int], progress: dict) -> None:
    start = idx * CHUNK_SIZE
    end = min(start + CHUNK_SIZE - 1, EXPECTED_SIZE - 1)
    expected_len = end - start + 1

    for attempt in range(1, 15):
        try:
            req = urllib.request.Request(
                URL,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "PSG-Dataset-Downloader/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status}")
                buf = bytearray()
                while len(buf) < expected_len:
                    piece = resp.read(min(1024 * 1024, expected_len - len(buf)))
                    if not piece:
                        break
                    buf.extend(piece)
            if len(buf) != expected_len:
                raise RuntimeError(f"Short read {len(buf)} != {expected_len}")

            with file_lock:
                fh.seek(start)
                fh.write(buf)
                fh.flush()

            with state_lock:
                done.add(idx)
                progress["bytes"] += expected_len
                if len(done) % 10 == 0 or len(done) == progress["total_chunks"]:
                    save_done(done)
                    dt = max(time.time() - progress["t0"], 1e-6)
                    mb_s = progress["bytes"] / 1e6 / dt
                    pct = 100.0 * len(done) / progress["total_chunks"]
                    rem_s = ((progress["total_chunks"] - len(done)) * CHUNK_SIZE) / max(mb_s * 1e6, 1.0)
                    print(
                        f"[dodo] {len(done)}/{progress['total_chunks']} ({pct:.1f}%) | "
                        f"{mb_s:.2f} MB/s | ETA {rem_s/60:.1f} min",
                        flush=True,
                    )
            return
        except Exception as e:
            wait = min(30, 2 * attempt)
            if attempt >= 5:
                print(f"[dodo] chunk {idx} attempt {attempt} err: {e}; retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Chunk {idx} failed after 14 attempts")


def verify_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total_chunks = (EXPECTED_SIZE + CHUNK_SIZE - 1) // CHUNK_SIZE
    done = load_done()

    if not OUT_PATH.exists():
        print(f"[dodo] Pre-allocating {OUT_PATH} ({EXPECTED_SIZE/1e9:.2f} GB)...", flush=True)
        with OUT_PATH.open("wb") as f:
            f.seek(EXPECTED_SIZE - 1)
            f.write(b"\0")
    elif OUT_PATH.stat().st_size != EXPECTED_SIZE:
        with OUT_PATH.open("r+b") as f:
            f.seek(EXPECTED_SIZE - 1)
            f.write(b"\0")

    todo = [i for i in range(total_chunks) if i not in done]
    print(f"[dodo] Resuming: {len(done)}/{total_chunks} chunks done, {len(todo)} remaining ({WORKERS} threads)", flush=True)

    progress = {"bytes": 0, "t0": time.time(), "total_chunks": total_chunks}
    if todo:
        with OUT_PATH.open("r+b") as fh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
                futs = [ex.submit(download_chunk, i, fh, done, progress) for i in todo]
                for fu in concurrent.futures.as_completed(futs):
                    fu.result()
        save_done(done)

    print("[dodo] Download complete! Verifying official Zenodo MD5...", flush=True)
    got = verify_md5(OUT_PATH)
    print(f"[dodo] MD5 got={got} expected={EXPECTED_MD5} match={got == EXPECTED_MD5}", flush=True)
    if got != EXPECTED_MD5:
        print("[dodo] ERROR: MD5 mismatch!", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
