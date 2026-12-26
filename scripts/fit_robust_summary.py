"""Test grouped corrections for ten-minute occupancy summaries, offline only."""
import argparse
import csv
from pathlib import Path

import numpy as np

from fit_summary import check, fit_summary
from train_selectors import credit, data_groups, sha256_file, write_json


def fit_grouped(keys, x, y):
    """Favor shifts supported on both dates and across different sessions."""
    days = sorted(set(k[:2] for k in keys))
    if days != ["27", "28"] or not (len(keys) == len(x) == len(y)):
        raise ValueError("expected two matching training dates")
    shifts = np.arange(-2., 2.01, .25)
    rewards = credit("occupancy", abs(x[:, None] + shifts - y[:, None]))
    gains = rewards - rewards[:, 8:9]
    grid = np.arange(101)
    trial_scores = {}
    for key in np.unique(keys):
        mask = keys == key
        w = np.exp(-.5 * ((grid[:, None] - x[mask]) / 3.) ** 2)
        # Limit each trial's influence and shrink sparse neighborhoods.
        trial_scores[key] = (w @ gains[mask]) / (w.sum(axis=1, keepdims=True) + 8.)
    bounds = []
    for day in days:
        scores = np.stack([s for k, s in trial_scores.items() if k.startswith(day)])
        if len(scores) < 2:
            raise ValueError("at least two sessions per date required")
        bounds.append(scores.mean(0) - scores.std(0, ddof=1) / np.sqrt(len(scores)))
    worst = np.minimum(*bounds) - .001 * abs(shifts)
    offsets = shifts[worst.argmax(axis=1)]
    # At the boundaries and where evidence is weak, use the input unchanged.
    return np.where((grid >= 3) & (grid <= 97) & (worst.max(1) > .001), offsets, 0.)


def train(radio, data, out):
    if out.exists():
        raise FileExistsError(out)
    keys, values = [], []
    with radio.open(encoding="utf-8-sig") as stream:
        for key, _, _, _, task, *row in csv.reader(stream):
            if task != "occupancy":
                continue
            a = np.asarray(row, float)
            if (key[:2] not in ("27", "28", "29") or len(a) != 15
                    or not np.all((a >= 0) & (a <= 100))):
                raise ValueError("invalid channel sequence")
            keys.append(key)
            values.append([a[:10].mean(), a[10:].mean()])
    x, y = np.asarray(values).T
    keys = np.asarray(keys)
    hold = np.char.startswith(keys, "29")
    if not hold.any():
        raise ValueError("missing evaluation date")
    plain = fit_summary(x[~hold], y[~hold])
    robust = fit_grouped(keys[~hold], x[~hold], y[~hold])
    sources = []
    for _, key, part, _, occ, _ in data_groups(data):
        if part == "date":
            for a in occ.values():
                if np.isfinite(a[:10]).any() and np.isfinite(a[10:]).all():
                    sources.append((np.nanmean(a[:10]), a[10:].mean()))
    s, t = np.array(sources).T
    report = dict(train=int((~hold).sum()), trials=len(set(keys[~hold])),
                  source_sha256=sha256_file(radio))
    for name, offsets in (("pooled", plain), ("grouped", robust)):
        def evaluate(mask):
            return check(x[mask], y[mask], offsets)
        report[name] = dict(offsets=offsets.tolist(), channel29=evaluate(hold),
                            source29=check(s, t, offsets),
                            by_trial={k: evaluate(keys == k) for k in sorted(set(keys[hold]))})
        print(name, report[name]["channel29"], report[name]["source29"])
    write_json(out, report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("radio", "data", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    train(**vars(ap.parse_args()))
