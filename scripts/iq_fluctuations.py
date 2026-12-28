"""Measure short signal fluctuations for offline augmentation, without future labels.

Use only training files when sampling perturbations. A window measures 1M IQ
samples, never one minute. The extracted statistics do not calibrate dBV/m.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import zlib

import numpy as np


def unpack(chunk, check):
    # HDF5 filters for this data set are shuffle followed by deflate.
    data = zlib.decompress(chunk)
    if len(data) != 8000000:
        raise ValueError("unexpected IQ chunk length")
    x = np.frombuffer(data, "u1").reshape(4, -1).T.copy().view("<f4").reshape(2, -1)
    if zlib.crc32(x) != check or not np.isfinite(x).all():
        raise ValueError("invalid IQ payload")
    return x


def moments(task):
    x = unpack(*task)
    # Aggregate all samples into short contiguous blocks. No reliance on IQ sign.
    x = x.reshape(2, 100, -1)
    power = np.square(x).sum(axis=(0, 2), dtype=np.float64) / x.shape[2]
    levels = 10 * np.log10(np.maximum(power, 1.e-12))
    low, mid, high = np.percentile(levels, [10, 50, 90])
    return mid, high - low, np.mean(levels > low + 3), np.mean(power == 0)


def dates(paths):
    dates = []
    for name in paths:
        eligible = [d for d in (27,28) if f"08-{d}-26-" in name or f"202608{d}_" in name]
        if len(eligible)!=1:
            raise ValueError("unverified recording date")
        dates.append(eligible[0])
    return np.asarray(dates)


def extract(index, out, workers):
    import h5py
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(index, "r") as f:
        shard = f["shards"]
        names = shard["path"].asstr()[:]
        bounds = list(zip(shard["global_start"][:], shard["global_stop"][:]))
        owner = f["windows/source_id"][:]
        checks = f["windows/crc32_float32_le"][:]
        split = f["sources/split"].asstr()[:]
        kind = f["sources/kind"].asstr()[:]
        paths = f["sources/path"].asstr()[:]
        fs = f["sources/fs_hz"][:]
        start = f["windows/start"][:]
        if not np.all(f["windows/length"][:] == 1000000):
            raise ValueError("window length mismatch")
    dates(paths)
    cursor = 0
    with ThreadPoolExecutor(workers) as pool:
        for number, (name, (lo, hi)) in enumerate(zip(names, bounds), 1):
            if lo != cursor or hi <= lo:
                raise ValueError("non-contiguous IQ archive")
            cursor = hi
            dest = out / f"features_{number:03d}.npz"
            if dest.exists():
                with np.load(dest, allow_pickle=False) as part:
                    np.testing.assert_array_equal(part["crc"], checks[lo:hi])
                continue
            rows = []
            with h5py.File(index.parent / name, "r") as f:
                q = f["iq"]
                if (not f.attrs["complete"] or f.attrs["global_start"] != lo or
                        f.attrs["global_stop"] != hi or q.chunks != (1,2,1000000)
                        or q.compression != "gzip" or not q.shuffle or q.fletcher32
                        or q.dtype != np.dtype("<f4") or len(q) != hi - lo):
                    raise ValueError("unsupported IQ format")
                queue = deque()
                for i in range(len(q)):
                    mask, raw = q.id.read_direct_chunk((i,0,0))
                    if mask:
                        raise ValueError("skipped filter")
                    queue.append(pool.submit(moments, (raw, int(checks[lo+i]))))
                    if len(queue) >= 3*workers:
                        rows.append(queue.popleft().result())
                rows.extend(j.result() for j in queue)
            tmp = dest.with_suffix(".part.npz")
            np.savez(tmp, values=np.asarray(rows), crc=checks[lo:hi])
            tmp.replace(dest)
            print(number, name, int(hi), flush=True)
    if cursor != len(owner):
        raise ValueError("incomplete signal features")
    arrays = []
    for number in range(1, len(names)+1):
        with np.load(out / f"features_{number:03d}.npz", allow_pickle=False) as part:
            arrays.append(part["values"])
    np.savez(out/"iq.npz", values=np.vstack(arrays), owner=owner, start=start, fs=fs,
             train=split=="train", is_wav=kind=="wav", crc=checks)
    print("complete", len(owner), int((split[owner]=="train").sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=5)
    extract(**vars(ap.parse_args()))
