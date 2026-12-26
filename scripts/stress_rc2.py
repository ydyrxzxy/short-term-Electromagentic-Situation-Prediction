"""Repeat paired history corruptions. Replicates share the same reference tracks."""
import argparse
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from train_rc2 import REFERENCE
from train_selectors import TrackEngine, data_groups, history, sha256_file, write_json
from verify_v11 import load_pair, stats, track_score

SCENARIOS = ("noise", "irregular", "mixed", "early_mixed")


def corrupt(past, scenario, rng):
    a = past.copy()
    if scenario == "noise":
        a[:, 1:] += rng.normal(0, 10, (len(a), 2))
    elif scenario in ("outage", "outage_noise"):
        gap = rng.integers(45,241)
        a = a[a[:,0] < 600-gap]
        if scenario == "outage_noise":
            a = a[rng.random(len(a)) < .8]
            a[:,1:] += rng.normal(0,7,(len(a),2))
    elif scenario == "irregular":
        a = a[rng.random(len(a)) < .25]
        a[:, 1:] += np.cumsum(rng.normal(0, .8, (len(a), 2)), axis=0)
    elif scenario in ("mixed", "early_mixed"):
        a = a[rng.random(len(a)) < .7]
        a[:, 1:] += rng.normal(0, 7, (len(a), 2))
        if len(a):
            start = a[-1, 0] - rng.integers(0, 90)
            bad = (a[:, 0] >= start) & (a[:, 0] < start + 10)
            theta = rng.uniform(0, 2*np.pi)
            a[bad, 1:] += 400 * np.array([np.cos(theta), np.sin(theta)])
    else:
        raise ValueError(scenario)
    return a


def setup(inputs, configs):
    global pair, groups
    pair, groups = configs, inputs


def repeat(job):
    scenario, seed = job
    rng = np.random.default_rng(seed)
    cut = 480 if scenario == "early_mixed" else 600
    rows = []
    for key, tracks in groups:
        observed = {k: corrupt(a[a[:, 0] < cut], scenario, rng) for k, a in sorted(tracks.items())}
        ds = history(key, observed, cut)
        results = []
        for cfg in pair:
            pred = TrackEngine(ds, cfg).predict(ds.origin_utc)
            if pred["diagnostics"].get("runtime_fallbacks"):
                raise ValueError(pred["warnings"])
            results.append({r["trajectory_id"]: r for r in pred["tracks"]})
        for k, seq in tracks.items():
            truth = seq[(seq[:, 0] >= cut) & (seq[:, 0] < cut + 300)].copy()
            if len(truth):
                truth[:, 0] -= cut
                rows.append([track_score(d.get(k), truth) for d in results])
    return scenario, stats(rows)


def run(data, reference, candidate, output, count, workers, seed, outages=False):
    if output.exists():
        raise FileExistsError(output)
    if count < 2:
        raise ValueError("at least two replicates required")
    configs = load_pair(candidate, reference)
    inputs = [(key, tracks) for _, key, part, _, _, tracks in data_groups(data)
              if part != "train" and tracks]
    if not inputs:
        raise ValueError("no evaluation tracks")
    scenarios = SCENARIOS + (("outage","outage_noise") if outages else ())
    jobs = [(name, seed + i) for name in scenarios for i in range(count)]
    results = defaultdict(list)
    with Pool(workers, initializer=setup, initargs=(inputs, configs)) as pool:
        for name, row in pool.imap(repeat, jobs):
            results[name].append(row)
    report = {}
    for name, rows in results.items():
        scores = np.array([[r["baseline"], r["candidate"]] for r in rows])
        delta = scores[:, 1] - scores[:, 0]
        report[name] = dict(tracks=rows[0]["n"], baseline=scores[:, 0].mean(),
                            candidate=scores[:, 1].mean(), delta_min=delta.min(),
                            delta_max=delta.max(), improved=int((delta > 1e-8).sum()),
                            declined=int((delta < -1e-8).sum()))
        print(name, report[name])
    write_json(output, dict(reference=sha256_file(reference), candidate=sha256_file(candidate),
                            count=count, first_seed=seed, metrics=report))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, default=REFERENCE)
    for name in ("data", "candidate", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=37000000)
    ap.add_argument("--outages", action="store_true")
    run(**vars(ap.parse_args()))
