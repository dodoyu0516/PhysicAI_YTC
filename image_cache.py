"""Lossless, disk-backed image cache shared by both Galaxy10 notebooks.

The official gzip chunks span 555 images. Random single-image reads repeatedly
decompress those chunks. Copy chunk-aligned image slabs once into a contiguous
uint8 .npy file; keep the source HDF5 and all image indices unchanged.
"""
import json
import math
import os
import time
import uuid
from pathlib import Path

import h5py
import numpy as np
from download_dataset import DATA_SHA256, sha256_file


def prepare_image_cache(source, expected_sha256=DATA_SHA256, *, source_verified=False):
    """Return a validated cache path; source_verified is only for callers that just hashed source.

Default callers verify the source checksum. Notebooks call ensure_dataset first,
then pass source_verified=True to avoid hashing the same 2.54 GB file twice.
Cache reuse validates its manifest, shape, dtype, byte size, and modification time.
"""
    source = Path(source).resolve()
    expected_sha256 = expected_sha256.lower()
    if not source_verified:
        print('Verifying source before preparing image cache...', flush=True)
        if sha256_file(source) != expected_sha256:
            raise ValueError('Source SHA-256 mismatch; no cache was written.')
    before = source.stat()
    with h5py.File(source, 'r') as handle:
        images = handle['images']
        shape, dtype = tuple(images.shape), images.dtype
        if len(shape) != 4 or shape[-1] != 3 or dtype != np.uint8:
            raise ValueError(f'Expected NHWC uint8 images, found {shape}, {dtype}')
        block_size = images.chunks[0] if images.chunks else min(256, shape[0])
    directory = source.parent / 'cache'
    directory.mkdir(exist_ok=True)
    target = directory / f'{source.stem}.images-{expected_sha256[:12]}-v1.npy'
    manifest_path = target.with_suffix('.json')
    expected = {'version': 1, 'source_sha256': expected_sha256,
                'shape': list(shape), 'dtype': 'uint8'}
    if target.exists() or manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            assert all(manifest[k] == v for k, v in expected.items())
            assert manifest['cache_bytes'] == target.stat().st_size
            assert manifest['cache_mtime_ns'] == target.stat().st_mtime_ns
            mapped = np.load(target, mmap_mode='r', allow_pickle=False)
            try:
                assert mapped.shape == shape and mapped.dtype == dtype
            finally:
                mapped._mmap.close()
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            raise RuntimeError(f'Incomplete or changed cache: {target}. Inspect/remove this cache and its JSON, then retry. Source was not changed.') from exc
        print(f'Using existing image cache: {target}', flush=True)
        return target

    lock_path = target.with_suffix('.lock')
    try:
        lock = lock_path.open('x', encoding='utf-8')
    except FileExistsError as exc:
        raise RuntimeError(f'Cache preparation is already running, or a previous process left {lock_path}. Wait; only remove the lock after confirming no cache builder is running.') from exc
    partial = target.with_name(target.name + '.' + uuid.uuid4().hex + '.part')
    manifest_partial = partial.with_suffix('.json.part')
    mapped = None
    started = time.perf_counter()
    try:
        with lock:
            lock.write(f'pid={os.getpid()}\n')
        print(f'Preparing lossless uint8 cache ({math.prod(shape) / 1024**3:.2f} GiB extra disk; source unchanged)...', flush=True)
        mapped = np.lib.format.open_memmap(partial, mode='w+', dtype=dtype, shape=shape)
        with h5py.File(source, 'r') as handle:
            images = handle['images']
            for start in range(0, shape[0], block_size):
                end = min(start + block_size, shape[0])
                mapped[start:end] = images[start:end]
                elapsed = time.perf_counter() - started
                eta = elapsed / end * (shape[0] - end)
                print(f'Cache {end}/{shape[0]} ({end/shape[0]:.1%}) | {elapsed:.1f}s elapsed | ETA {eta:.1f}s', flush=True)
        mapped.flush()
        mapped._mmap.close()
        mapped = None
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError('Source changed during cache preparation; refusing to publish cache.')
        partial.replace(target)
        manifest = {**expected, 'cache_bytes': target.stat().st_size,
                    'cache_mtime_ns': target.stat().st_mtime_ns,
                    'build_seconds': time.perf_counter() - started}
        manifest_partial.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        manifest_partial.replace(manifest_path)
        print(f'Image cache ready: {target}', flush=True)
        return target
    finally:
        if mapped is not None:
            mapped._mmap.close()
        partial.unlink(missing_ok=True)
        manifest_partial.unlink(missing_ok=True)
        lock_path.unlink(missing_ok=True)


def load_cached_images(path):
    """Memory-map on disk, not a full RAM copy. Callers copy only the requested image."""
    return np.load(path, mmap_mode='r', allow_pickle=False)
