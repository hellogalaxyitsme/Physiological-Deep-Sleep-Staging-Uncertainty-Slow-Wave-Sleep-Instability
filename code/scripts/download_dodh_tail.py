"""Resumable multi-threaded HTTP Range downloader for the missing tail of Zenodo 15900394 dodh.zip."""
import concurrent.futures
import hashlib
import os
import sys
import time
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/15900394/files/dodh.zip/content"
START_BYTE = 18713858048
TOTAL_SIZE = 21872016217
CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB chunks
WORKERS = 10


def download_chunk(args):
    idx, s, e, part_path = args
    expected = e - s + 1
    if part_path.exists() and part_path.stat().st_size == expected:
        return idx, expected, True
    for attempt in range(8):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={s}-{e}"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:
                    raise RuntimeError(f"Expected 206, got {resp.status}")
                data = resp.read()
            if len(data) != expected:
                raise RuntimeError(f"Short read {len(data)} != {expected}")
            tmp = part_path.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, part_path)
            return idx, expected, False
        except Exception as exc:
            wait = min(30, 2 ** attempt)
            print(f"[chunk {idx}] attempt {attempt+1} failed: {exc}; retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Chunk {idx} failed after retries")


def main():
    out_dir = Path(sys.argv[1])
    parts_dir = out_dir / "dodh_tail_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    tail_file = out_dir / "dodh_tail.bin"

    tasks = []
    pos = START_BYTE
    idx = 0
    while pos < TOTAL_SIZE:
        end = min(pos + CHUNK_SIZE - 1, TOTAL_SIZE - 1)
        tasks.append((idx, pos, end, parts_dir / f"part_{idx:05d}.bin"))
        pos = end + 1
        idx += 1

    remaining_bytes = TOTAL_SIZE - START_BYTE
    print(f"Downloading dodh.zip tail: {remaining_bytes/1e9:.3f} GB in {len(tasks)} chunks ({WORKERS} workers)", flush=True)
    t0 = time.time()
    done_bytes = 0
    done_count = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for idx, nbytes, cached in ex.map(download_chunk, tasks):
            done_bytes += nbytes
            done_count += 1
            if done_count % 20 == 0 or done_count == len(tasks):
                dt = max(time.time() - t0, 1e-6)
                rate = done_bytes / dt / 1e6
                pct = 100.0 * done_bytes / remaining_bytes
                print(f"Progress: {done_count}/{len(tasks)} chunks ({pct:.1f}%) | {done_bytes/1e9:.2f}/{remaining_bytes/1e9:.2f} GB | {rate:.2f} MB/s", flush=True)

    print("Concatenating tail parts into dodh_tail.bin...", flush=True)
    with tail_file.open("wb") as out:
        for idx, s, e, p in tasks:
            out.write(p.read_bytes())
    assert tail_file.stat().st_size == remaining_bytes, "Tail size mismatch!"
    md5 = hashlib.md5()
    with tail_file.open("rb") as f:
        for b in iter(lambda: f.read(16 * 1024 * 1024), b""):
            md5.update(b)
    print(f"DONE dodh_tail.bin: {tail_file.stat().st_size:,} bytes, tail_md5={md5.hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
