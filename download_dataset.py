"""Verify existing Galaxy10 data or recover missing/corrupt blocks from Zenodo."""
import hashlib
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from filelock import FileLock, Timeout

DATA_URL = "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5?download=1"
DATA_SHA256 = "19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571"
SIZE = 2735267419
BLOCK = 16 * 1024**2


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class NoRanges(Exception):
    pass


def fetch_block(url, index, digest):
    start = index * BLOCK
    end = min(start + BLOCK, SIZE) - 1
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                if response.status == 200:
                    raise NoRanges
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
                    raise IOError("Unexpected range response")
                data = response.read(end - start + 2)
            if len(data) != end-start+1 or hashlib.sha256(data).hexdigest() != digest:
                raise IOError(f"Invalid data in block {index}")
            return data
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 416, 500, 501):
                raise NoRanges from exc
            raise
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def download(path, expected, url):
    part = path.with_suffix(path.suffix + ".part")
    hashes = json.loads(Path(__file__).with_name("galaxy10_chunks.json").read_text())
    missing = []
    print("Checking saved blocks...", flush=True)
    with part.open("r+b" if part.exists() else "w+b") as out:
        for i, digest in enumerate(hashes):
            if hashlib.sha256(out.read(BLOCK)).hexdigest() != digest:
                missing.append(i)
        print(f"Verified {len(hashes)-len(missing)}/{len(hashes)} blocks. Fetching {len(missing)}.", flush=True)
        try:
            def store(i, data):
                out.seek(i*BLOCK)
                out.write(data)
                out.flush()
            if missing:
                i = missing[0]
                store(i, fetch_block(url, i, hashes[i]))
            with ThreadPoolExecutor(max_workers=3) as pool:
                # Bound queued data and persist completed blocks after each group.
                for offset in range(1, len(missing), 3):
                    group = missing[offset:offset+3]
                    futures = [(i, pool.submit(fetch_block, url, i, hashes[i])) for i in group]
                    for i, future in futures:
                        store(i, future.result())
                    print(f"Verified {len(hashes)-len(missing)+offset+len(group)}/{len(hashes)} blocks", flush=True)
            out.truncate(SIZE)
        except NoRanges:
            # Keep existing good bytes until the full replacement is verified.
            print("Server ignores ranges. Reading one stream and saving only verified blocks.", flush=True)
            with urllib.request.urlopen(url, timeout=60) as response:
                for i, digest in enumerate(hashes):
                    data = response.read(min(BLOCK, SIZE-i*BLOCK))
                    if hashlib.sha256(data).hexdigest() != digest:
                        raise IOError(f"Invalid or incomplete stream at block {i}; valid blocks retained.")
                    store(i, data)
                    if i % 8 == 0:
                        print(f"Verified stream block {i+1}/{len(hashes)}", flush=True)
            out.truncate(SIZE)
    actual = sha256_file(part)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: expected {expected}, got {actual}. Partial file retained.")
    part.replace(path)
    return path


def ensure_dataset(path, expected_sha256=DATA_SHA256, url=DATA_URL):
    path = Path(path)
    expected = expected_sha256.lower()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(path) + ".lock", timeout=0):
            if path.exists():
                actual = sha256_file(path)
                if actual != expected:
                    raise ValueError(f"{path}: expected {expected}, got {actual}. Existing file preserved.")
                return path
            if expected != DATA_SHA256:
                raise ValueError("Block repair requires the official Galaxy10 checksum.")
            return download(path, expected, url)
    except Timeout as exc:
        raise RuntimeError("Another downloader is using this dataset; wait for it to finish.") from exc


if __name__ == "__main__":
    print(ensure_dataset(Path(__file__).resolve().parent / "data" / "Galaxy10_DECals.h5"))
