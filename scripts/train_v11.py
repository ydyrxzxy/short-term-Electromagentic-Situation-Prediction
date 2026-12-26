"""Fit trajectory corrections against the frozen V1.0 integration pipeline."""
import argparse
from collections import Counter
import json
from multiprocessing import Pool
from pathlib import Path
import shutil

import numpy as np

from train_motion import serialize, simulate
from train_selectors import (CONFIG, TrackEngine, data_groups, history, load_config, read_json,
                             sha256_file, write_json)
from train_v1 import TRAIN, scores
from ctp3.engines.refinement import ACTIONS, predict_gains

REFERENCE = CONFIG.with_name("official_pipeline.json")
FIRST_SEED = 11000000


def setup():
    global reference
    reference = load_config(REFERENCE)
    if not reference.get("selectors.loaded") or reference.get("track.refinement_model"):
        raise ValueError("expected unmodified V1.0 release with verified weights")


def examples(key, sequences, cut, observed):
    ds = history(key, observed, cut)
    if not ds.tracks:
        return
    log = {}
    result = TrackEngine(ds, reference).predict(ds.origin_utc, refinement_log=log)
    if result["warnings"]:
        raise ValueError(result["warnings"])
    for name, (anchor, base, options) in log.items():
        full = sequences[name]
        target = full[(full[:,0] >= cut) & (full[:,0] < cut+300)].copy()
        target[:,0] -= cut
        if (len(target) < 150 or target[0,0] > 15 or target[-1,0] < 280
                or np.max(np.diff(target[:,0])) > 30):
            continue
        features, paths, eligible, _ = options
        # Score the post-constraint path, including the submitted boundary.
        old = scores(anchor[None], base, target)
        gain = []
        for path in paths:
            diff = scores(anchor[None], path, target) - old
            # Penalise losing full-credit points more heavily than gaining them.
            gain.append(diff.mean() - .35*np.maximum(-diff, 0).mean())
        yield name, features, gain, eligible


def perturb(seq, rng, mode):
    a = seq.copy()
    if mode == 1:
        a = a[rng.random(len(a)) > .25]
        a[:,1:] += rng.normal(0, 5, (len(a), 2))
    elif mode == 2:
        if len(a):
            a = a[a[:,0] < a[-1,0]-rng.integers(5,65)]
    elif mode == 3 and len(a):
        # Correlated short runs of swapped fixes during the observed interval.
        mask = np.isin(a[:,0]//4, rng.choice(np.arange(150), 24, replace=False))
        a[mask,1:] = a[0,1:]+rng.normal(0,450,2)+rng.normal(0,3,(mask.sum(),2))
    return a


def simulation(index):
    seed = FIRST_SEED + index
    family = TRAIN[index % len(TRAIN)]
    seq = simulate(seed, family)
    rng = np.random.default_rng(seed+1000000)
    mode = rng.choice(4, p=[.64,.16,.08,.12])
    observed = perturb(seq[seq[:,0] < 600], rng, mode)
    return next(examples("28_0855", {"sim":seq}, 600, {"sim":observed}), None)


def train(data, run, out, count, workers):
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor
    if not 1000 <= count <= 100000:
        raise ValueError("need 1000 to 100000 simulated histories")
    setup()
    manifest = read_json(run/"split.json")
    for name, digest in manifest["inputs"].items():
        if sha256_file(data/name) != digest:
            raise ValueError(f"changed source {name}")
    out.mkdir(parents=True, exist_ok=False)
    ids, rows = [], []
    rng = np.random.default_rng(110)
    for _, key, part, _, _, seq in data_groups(data):
        if part != "train" or not seq:
            continue
        for cut in range(360,601,30):
            for mode in range(4):
                obs = {k:perturb(a[a[:,0]<cut], rng, mode) for k,a in seq.items()}
                for name, *row in examples(key, seq, cut, obs):
                    rows.append(row)
                    ids.append((key,name))
    groups = Counter(ids)
    print("real training series",len(groups),"eligible examples",len(ids),flush=True)
    with Pool(workers, initializer=setup) as pool:
        for i, row in enumerate(pool.imap(simulation,range(count),chunksize=12),1):
            if row is not None:
                rows.append(row[1:])
            if i % 1000 == 0:
                print("simulated",i,"eligible",len(rows)-len(ids),flush=True)
    nsim = len(rows)-len(ids)
    if not groups or nsim < 100:
        raise ValueError("insufficient fitting evidence")
    # Each real series shares one weight across all cuts and perturbations.
    w = [nsim*.25/len(groups)/groups[k] for k in ids] + [1.]*nsim
    x,y,eligible = map(np.array, zip(*rows))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid training row")
    forest = ExtraTreesRegressor(n_estimators=48, max_depth=9, min_samples_leaf=14,
                                 max_features=.85, random_state=110, n_jobs=1)
    forest.fit(x,y,sample_weight=w)
    model = dict(actions=list(ACTIONS), center=x.mean(0).tolist(),
                 scale=np.maximum(.25,x.std(0)).tolist(), margin=.075,
                 trees=[serialize(t.tree_) for t in forest.estimators_])
    exported = [predict_gains(f, model["trees"]) for f in x]
    np.testing.assert_allclose(exported, forest.predict(x), rtol=0, atol=1.e-9)
    artifact = out/"v11_motion.json"
    artifact.write_bytes(json.dumps(model,separators=(",",":"),allow_nan=False).replace("]],[[","]],\n[[").encode())
    cfg = read_json(REFERENCE)
    cfg.update(engine_version="ctp3-1.1.0-rc1",
               refinement=dict(file=artifact.name,sha256=sha256_file(artifact)))
    shutil.copyfile(REFERENCE.with_name(cfg["selectors"]["file"]),out/cfg["selectors"]["file"])
    write_json(out/"challenger_v11.json", cfg)
    meta = dict(inputs=manifest["inputs"],reference=sha256_file(REFERENCE),
                config_sha256=sha256_file(out/"challenger_v11.json"),
                refinement=cfg["refinement"]["sha256"], first_seed=FIRST_SEED, simulated=count,
                simulated_eligible=nsim,real_series=len(groups),real_examples=len(ids),
                eligible_by_action=dict(zip(ACTIONS,eligible.sum(0).tolist())),
                sklearn=sklearn.__version__,numpy=np.__version__)
    write_json(out/"split.json", meta)
    print("trained",meta,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data","run","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--count",type=int,default=18000)
    parser.add_argument("--workers",type=int,default=6)
    train(**vars(parser.parse_args()))
