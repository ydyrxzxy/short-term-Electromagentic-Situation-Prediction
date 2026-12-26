"""Cache frozen RC2 forecasts, observed histories and separate targets for training."""
from multiprocessing import Pool
from pathlib import Path
import argparse
import numpy as np
from train_selectors import (CONFIG, TrackEngine, data_groups, history, load_config,
                             read_json, sha256_file, write_json)
from train_motion import simulate
from train_v1 import TRAIN

REFERENCE = CONFIG.with_name("challenger_rc2.json")
FIRST_SEED = 43000000


def setup():
    global config
    config = load_config(REFERENCE)
    if not config.get("near_term.loaded") or config.get("recovery.loaded"):
        raise ValueError("frozen RC2 required")


def capture(key, series, cut, gap):
    obs = {k: a[a[:, 0] < cut-gap] for k,a in series.items()}
    ds = history(key, obs, cut)
    log = {}
    result = TrackEngine(ds,config).predict(ds.origin_utc, recovery_log=log)
    if result["diagnostics"].get("runtime_fallbacks"):
        raise ValueError(result["warnings"])
    for name, (past, anchor, path, basis) in log.items():
        seq = series[name]
        target = seq[(seq[:,0] >= cut) & (seq[:,0] < cut+300)].copy()
        target[:,0] -= cut
        if (len(target) < 150 or target[0,0] > 20 or target[-1,0] < 275
                or np.max(np.diff(target[:,0])) > 35):
            continue
        yield past, np.vstack([anchor,path]), basis, target, key+"_"+name


def dynamic(rng, kind):
    """Piecewise travel schedules, velocity variations and correlated GPS errors."""
    t = np.arange(900.)
    rate = rng.uniform(1.,20.)
    knots = np.arange(0,1001,100)
    factor = np.interp(t,knots,rng.uniform(.45,1.55,len(knots)))
    speed = rate*factor
    angles = np.full_like(t,rng.uniform(-np.pi,np.pi))
    if kind == 0:
        # A stable overall course with repeated acceleration and deceleration.
        knots = np.arange(0,900, rng.integers(40,140))
        speed = np.interp(t,knots,rate*rng.uniform(.35,1.65,len(knots)))
    elif kind == 1:
        for _ in range(rng.integers(2,7)):
            at = rng.integers(0,850)
            speed[at:at+rng.integers(25,180)] = 0.
            angles[at:] += rng.normal(0,.55)
    elif kind == 2:
        spacing = rng.integers(12,80)
        angles += np.cumsum(np.interp(t,np.arange(0,900,spacing),
                            rng.normal(0,.02,len(np.arange(0,900,spacing)))))
    elif kind == 3:
        leg = rng.uniform(45,260)
        sign = (-1.)**np.floor((t+rng.uniform(0,leg))/leg)
        speed = rate*sign*(.9+.1*factor)
    else:
        # Travel to a distant location, dwell, then sometimes go back.
        t0 = rng.integers(20,400)
        end = t0+rng.integers(40,230)
        back = end+rng.integers(20,480)
        speed = rate*(((t>=t0)&(t<end)).astype(float)-((t>=back)&(t<back+end-t0)))
    truth = np.cumsum(speed[:,None]*np.column_stack([np.cos(angles),np.sin(angles)]),axis=0)
    idx = np.cumsum(rng.integers(1,rng.integers(3,12),600))
    idx = idx[idx<600]
    pos = truth[idx]+rng.normal(0,rng.uniform(.15,14),(len(idx),2))
    pos += np.cumsum(rng.normal(0,.5,pos.shape),axis=0)
    if rng.random() < .7:
        for _ in range(rng.integers(1,9)):
            start = rng.integers(0,600)
            mask = (idx>=start)&(idx<start+rng.integers(3,19))
            pos[mask] = truth[0]+rng.normal(0,500,2)+rng.normal(0,4,(mask.sum(),2))
    return np.vstack([np.column_stack([idx,pos]),np.column_stack([t[600:],truth[600:]])])


def sample(i):
    rng = np.random.default_rng(FIRST_SEED+i+1000000)
    seq = (simulate(FIRST_SEED+i,TRAIN[(i//2)%len(TRAIN)]) if i%2
           else dynamic(rng,(i//2)%5))
    gap = int(rng.choice([0,0,0,0,20,45,60,90,120,180,240]))
    return next(capture("28_0855",{"sim":seq},600,gap), None)


def save(path, items):
    past,base,basis,truth,group = zip(*items)
    np.savez(path,past=np.concatenate(past),base=np.stack(base),basis=np.array(basis),
             truth=np.concatenate(truth),group=np.array(group),
             past_end=np.cumsum(list(map(len,past))),truth_end=np.cumsum(list(map(len,truth))))


def prepare(data, run, out, workers, count):
    if not 1000 <= count <= 100000:
        raise ValueError("expected 1000 to 100000 simulations")
    manifest = read_json(run/"split.json")
    if sha256_file(REFERENCE) != manifest["config_sha256"]:
        raise ValueError("RC2 changed")
    for f,digest in manifest["inputs"].items():
        if sha256_file(data/f) != digest:
            raise ValueError("data changed")
    setup()
    out.mkdir(parents=True,exist_ok=False)
    with Pool(workers,initializer=setup) as pool:
        batch = []
        for i,row in enumerate(pool.imap(sample, range(count), chunksize=10),1):
            if row is not None:
                batch.append(row)
            if i%1000 == 0 or i==count:
                save(out/f"sim_{i:06d}.npz",batch)
                batch = []
                print("generated",i,flush=True)
    rows = []
    for _,key,part,_,_,series in data_groups(data):
        if part != "train" or not series:
            continue
        for cut in range(300,601,60):
            for gap in (0,45,90,150,210):
                rows.extend(capture(key,series,cut,gap))
    save(out/"train.npz",rows)
    write_json(out/"manifest.json",dict(inputs=manifest["inputs"],reference=sha256_file(REFERENCE),
               simulated=count,first_seed=FIRST_SEED,real_windows=len(rows),
               shards={p.name:sha256_file(p) for p in sorted(out.glob("*.npz"))}))
    print("real",len(rows),"done")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("data","run","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--count",type=int,default=32000)
    ap.add_argument("--workers",type=int,default=8)
    prepare(**vars(ap.parse_args()))
