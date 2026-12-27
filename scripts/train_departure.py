"""Train a short-horizon motion selector without fitting to held-out RTK devices."""
from argparse import ArgumentParser
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from train_selectors import TrackEngine,load_config,history,sha256_file,write_json
from prepare_receiver import RC31
from train_v1 import scores
from train_motion import serialize
from ctp3.engines.refinement import predict_gains

SEED = 131000000


def setup():
    global cfg
    cfg = load_config(RC31)
    if not cfg.get("correction.loaded"):
        raise ValueError("need RC3.1 weights")


def simulate_departure(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(900.)
    start = rng.integers(460,574)
    stop = rng.integers(592,665) if rng.random()<.5 else rng.integers(665,850)
    heading = rng.uniform(-np.pi,np.pi)
    rate = rng.uniform(3.,19.)
    velocity = np.minimum(np.clip((t-start)/rng.uniform(2.,20.),0,1),
                          np.clip((stop-t)/rng.uniform(2.,40.),0,1))*rate
    yaw = np.cumsum(rng.normal(0.,rng.uniform(.001,.02),900))
    direction = heading+yaw+rng.uniform(-2.,2.)*np.clip((t-rng.integers(585,740))/25.,0,1)
    xy = np.cumsum(velocity[:,None]*np.column_stack([np.cos(direction),np.sin(direction)]),axis=0)
    if rng.random()<.35:
        # Reversal at an unknown time, including a turn before the cutoff.
        turn = rng.integers(595,680)
        xy[turn:] = xy[np.maximum(0,turn-np.arange(len(xy)-turn))]
    guest = rng.normal(0.,650.,2)
    wrong = np.zeros(900,bool)
    for _ in range(rng.integers(15,80)):
        i = rng.integers(0,595)
        wrong[i:min(599,i+rng.integers(1,9))] = True
    obs = xy.copy()
    obs[wrong] = guest
    if rng.random()<.17:
        # Include misleading motion bursts where the real target remains still.
        xy[:] = 0.
    obs[:600] += rng.normal(0,rng.uniform(.1,10.),(600,2))
    idx = np.flatnonzero(rng.random(600)<rng.uniform(.55,1.))
    return np.column_stack([idx,obs[idx]]),np.column_stack([t[600:]-600,xy[600:]])


def example(i):
    hist,truth = simulate_departure(SEED+i)
    ds = history("28_0855",{"sim":hist},600)
    log = {}
    run = TrackEngine(ds,cfg).predict(ds.origin_utc,departure_log=log)
    if run["diagnostics"].get("runtime_fallbacks"):
        raise ValueError(run["warnings"])
    if not log:
        return None
    anchor,path,(x,options) = log["sim"]
    old = scores(np.asarray(anchor)[None,:],path,truth)
    delta = np.stack([scores(p[:1],p[1:],truth)-old for p in options])
    return x,(delta-.6*np.maximum(-delta,0.)).mean(1)


def train(out,count,workers):
    from sklearn.ensemble import ExtraTreesRegressor
    if out.exists() or not 1000<=count<=100000:
        raise ValueError("need new output and 1000 to 100000 simulations")
    with Pool(workers,initializer=setup) as pool:
        data = [r for r in pool.imap(example,range(count),chunksize=20) if r is not None]
    print("candidate count",len(data),flush=True)
    if len(data)<200:
        raise ValueError("insufficient examples")
    x,y = map(np.stack,zip(*data))
    model = ExtraTreesRegressor(n_estimators=32,max_depth=6,min_samples_leaf=20,
                                max_features=.85,random_state=73,n_jobs=1)
    model.fit(x,y)
    forest = [serialize(t.tree_) for t in model.estimators_]
    np.testing.assert_allclose(model.predict(x),[predict_gains(u,forest) for u in x],atol=1.e-9)
    write_json(out,dict(count=count,seed=SEED,n=len(x),reference=sha256_file(RC31),
               model=dict(center=x.mean(0).tolist(),scale=np.maximum(.3,x.std(0)).tolist(),
                          margin=.02,trees=forest)))


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--count",type=int,default=8000)
    train(**vars(ap.parse_args()))
