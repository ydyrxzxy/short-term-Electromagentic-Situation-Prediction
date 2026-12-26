"""Augment real training trajectories with randomized noisy paths, then fit ExtraTrees."""
import argparse
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from train_selectors import (CONFIG, data_groups, examples, read_json, write_json, sha256_file)
from ctp3.engines.selection import forest_gain, select

FAMILIES = ("rest", "linear", "stop", "return", "lap", "wander", "depart", "pause")
NOVEL = ("turn", "ellipse")
RECOVERY = ("arrive", "arrive", "switch", "interrupted", "switch_move", "station")


def simulate(seed, family):
    rng = np.random.default_rng(seed)
    t = np.arange(900.)
    speed = rng.uniform(.5, 16)
    change = rng.uniform(360, 840)
    x, y = t * speed, np.zeros_like(t)
    if family in ("arrive", "interrupted"):
        arrival = rng.uniform(510, 690)
        duration = rng.uniform(100, 450)
        x = speed*np.maximum(0, duration/2 - abs(t-arrival+duration/2))
        if family == "interrupted":
            y = speed*np.maximum(0, t-arrival-rng.uniform(5,150))
    elif family in ("station", "switch", "switch_move"):
        if family == "station":
            x *= 0
        else:
            x = np.maximum(0, t-rng.uniform(330,600))*speed
            if family == "switch":
                x = np.minimum(x, speed*rng.uniform(15,110))
    elif family == "rest":
        x *= 0
    elif family == "stop":
        x = speed*np.minimum(t, change)
    elif family == "return":
        half = rng.uniform(50, 360)
        x = abs((t+rng.uniform(0,half*2)) % (2*half)-half)*speed
    elif family in ("lap", "ellipse"):
        period = rng.uniform(70, 400)
        angle = t * (2*np.pi/period) + rng.uniform(-np.pi,np.pi)
        radius = speed * period / (2*np.pi)
        x = radius*np.cos(angle)
        y = radius*np.sin(angle)*(1 if family == "lap" else .45)
    elif family == "wander":
        a = np.cumsum(rng.normal(0, .15, len(t)))
        x, y = np.cumsum(speed*np.cos(a)), np.cumsum(speed*np.sin(a))
    elif family == "depart":
        x = speed*np.maximum(t-change, 0)
    elif family == "pause":
        x = speed*(t-np.clip(t-change, 0, rng.uniform(25,180)))
    elif family == "turn":
        y = speed*np.maximum(t-change, 0)
        x = speed*np.minimum(t, change)
    elif family != "linear":
        raise ValueError(family)
    angle = rng.uniform(-np.pi,np.pi)
    c, s = np.cos(angle), np.sin(angle)
    xy = np.column_stack([x*c-y*s,x*s+y*c])
    # Corrupt only the historical observations. Future labels stay at one Hz.
    idx = np.arange(0,600,int(rng.choice([1,1,2,5] if family in RECOVERY else [1,2,5,10])))
    idx = idx[rng.random(len(idx)) > rng.uniform(0,.3)]
    if rng.random() < .15:
        idx = idx[idx < 600-rng.integers(10,100)]
    obs = xy[idx] + rng.normal(0, 10**rng.uniform(-1,1.35),(len(idx),2))
    if family in RECOVERY:
        obs = xy[idx] + rng.normal(0,10**rng.uniform(-2,1),(len(idx),2))
        foreign = xy[0] + rng.normal(0,600,2)
        bad = rng.random(len(idx)) < rng.uniform(.04,.45)
        bad[idx >= 600-rng.integers(0,25)] = False
        obs[bad] = foreign + rng.normal(0,1,(bad.sum(),2))
    elif rng.random() < .25:
        bad = rng.random(len(idx)) < rng.uniform(.02,.35)
        obs[bad] = xy[rng.integers(0,600)] + rng.normal(0,350,2)
    return np.vstack([np.column_stack([idx,obs]),np.column_stack([t[600:],xy[600:]])])


def simulated_row(item):
    seed, family, recovery = item
    tracks = {"simulation": simulate(seed, family)}
    _, _, x, paths, scores = next(examples("28_0855", {}, {}, tracks, 10,
                                          extended=True, recovery=recovery))
    return family, x, list(paths), scores


def serialize(tree):
    nodes = []
    for i, feature in enumerate(tree.feature):
        if feature < 0:
            nodes.append([-1, *tree.value[i,:,0].tolist()])
        else:
            if tree.children_left[i] != i+1:
                raise ValueError("unexpected tree order")
            nodes.append([int(feature), float(tree.threshold[i]), int(tree.children_right[i])])
    return nodes


def train(data, run, out, workers, count, recovery):
    import sklearn
    from sklearn.ensemble import ExtraTreesRegressor

    if count < 100 or count > 100000:
        raise ValueError("count must be between 100 and 100000")
    manifest = read_json(run/"split.json")
    for file, digest in manifest["inputs"].items():
        if sha256_file(data/file) != digest:
            raise ValueError("source data changed")
    out.mkdir(parents=True, exist_ok=False)
    real = []
    for _, key, part, _, _, tracks in data_groups(data):
        if part == "train":
            for minute in range(6, 11):
                for _, name, x, paths, scores in examples(key, {}, {}, tracks, minute,
                                                        extended=True, recovery=recovery):
                    real.append(((key,name),x,list(paths),scores))
    counts = Counter(r[0] for r in real)
    print("real",len(counts),len(real),flush=True)
    with Pool(workers) as pool:
        rows = real.copy()
        families = FAMILIES + RECOVERY if recovery else FAMILIES
        jobs = [(10240+i,families[i%len(families)],recovery) for i in range(count)]
        for i, row in enumerate(pool.imap(simulated_row,jobs,chunksize=12),1):
            rows.append(row)
            if i%1000 == 0:
                print("training simulations",i,flush=True)
        x = np.stack([r[1] for r in rows])
        y = np.array([r[3] for r in rows])
        # Balance real data and simulation. All cuts of a real series share a vote.
        w = [count/len(counts)/counts[r[0]] for r in real] + [1.]*count
        fit = ExtraTreesRegressor(n_estimators=48, max_depth=8, min_samples_leaf=12,
                                 max_features=.8, random_state=81)
        fit.fit(x,y[:,1:]-y[:,:1],sample_weight=w)
        model = dict(names=rows[0][2][1:],extended=True,center=x.mean(0).tolist(),
                     scale=np.maximum(.1,x.std(0)).tolist(),margin=.06,
                     trees=[serialize(tree.tree_) for tree in fit.estimators_])
        if recovery:
            model["recovery"] = True
        for f, expected in zip(x[::31],fit.predict(x[::31])):
            np.testing.assert_allclose(forest_gain(f.astype(np.float32),model["trees"]),
                                       expected,rtol=0,atol=1.e-9)
        config = read_json(CONFIG)
        config["track"]["selector"] = model
        config["engine_version"] = "ctp3-0.8.1-experimental-motion"
        write_json(out/"experimental.json", config)
        manifest.update(config_sha256=sha256_file(out/"experimental.json"), sklearn=sklearn.__version__,
                        real_series=len(counts), real_cuts=len(real), simulations=count)
        write_json(out/"split.json",manifest)
        # Fresh random seeds and two additional motion families, never used to fit.
        test = tuple(dict.fromkeys(FAMILIES + NOVEL + (RECOVERY if recovery else ())))
        first_seed = 900000 if recovery else 800000
        jobs = [(first_seed+i,test[i%len(test)],recovery) for i in range(200*len(test))]
        scores = {k:[] for k in test}
        for family, f, names, target in pool.imap(simulated_row,jobs,chunksize=12):
            index, _ = select((f,dict(zip(names,range(len(names))))),model)
            scores[family].append([target[0],target[index],float(index!=0)])
        scores["all"] = sum(scores.values(),[])
        report = {}
        for k, rows in scores.items():
            a = np.array(rows)
            report[k] = dict(n=len(a),baseline=float(5*a[:,0].mean()),trained=float(5*a[:,1].mean()),
                             changed=int(a[:,2].sum()),wins=int((a[:,1]>a[:,0]).sum()),
                             losses=int((a[:,1]<a[:,0]).sum()))
            print(k,report[k],flush=True)
        write_json(out/"synthetic.json",report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data","run","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--count",type=int,default=8000)
    ap.add_argument("--recovery",action="store_true")
    train(**vars(ap.parse_args()))
