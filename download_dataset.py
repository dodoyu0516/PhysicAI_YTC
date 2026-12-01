"""Download the official Galaxy10 DECaLS file and verify its SHA-256."""
import hashlib
import time
import urllib.request
from pathlib import Path

DATA_URL = "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5?download=1"
DATA_SHA256 = "19aefc477c41bb7f77ff07599a6b82a038dc042f889a111b0d4d98bb755c1571"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_dataset(path, expected_sha256=DATA_SHA256, url=DATA_URL):
    path = Path(path)
    if path.exists():
        print(f"Verifying SHA-256: {path}", flush=True)
        if sha256_file(path) != expected_sha256.lower():
            raise ValueError(f"Checksum mismatch: {path}. Existing file was not changed.")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    print("Downloading Galaxy10 DECaLS (~2.54 GB); this can take several minutes.", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "PhysicAI-YTC/1.0"})
    received, last_print = 0, time.monotonic()
    try:
        # Re-running starts an interrupted download again; never trust a partial file.
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as target:
            total = response.headers.get("Content-Length", "unknown")
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                target.write(chunk)
                received += len(chunk)
                if time.monotonic() - last_print >= 10:
                    print(f"Downloaded {received / 1024**2:.0f} MiB; total bytes: {total}", flush=True)
                    last_print = time.monotonic()
        if sha256_file(partial) != expected_sha256.lower():
            raise ValueError("Downloaded file failed SHA-256 verification; re-run to download again.")
        partial.replace(path)
    except Exception:
        print(f"Download did not complete. Re-run to retry. Partial path: {partial}", flush=True)
        raise
    print(f"Verified dataset: {path}", flush=True)
    return path


if __name__ == "__main__":
    ensure_dataset(Path(__file__).resolve().parent / "data" / "Galaxy10_DECals.h5")
