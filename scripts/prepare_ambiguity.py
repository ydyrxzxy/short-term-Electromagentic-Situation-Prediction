"""Build stationary/moving identity ambiguities with shared causal histories."""
import argparse
from pathlib import Path
from multiprocessing import Pool

import numpy as np
from train_selectors import CONFIG, TrackEngine, history, load_config, sha256_file, write_json

RC32 = CONFIG.with_name("challenger_rc32.json")
FIRST_SEED = 191000000


def scene(seed):
    """Different futures deliberately share the same ambiguous observation stream."""
    rng = np.random.default_rng(seed)
    t = np.arange(600.)
    dt = np.arange(300.)
    home = rng.uniform(-1000,1000,2)
    rate = rng.uniform(2.,21.)
    angle = rng.uniform(-np.pi,np.pi)
    age = rng.uniform(23,260)
    elapsed = np.maximum(0.,t-600+age)
    v = rate*np.clip(elapsed/rng.uniform(1.,20.),0.,1.)
    omega = rng.uniform(-.015,.015)*rng.uniform()
    theta = angle+elapsed*omega+rng.normal(0.,.08,len(t)).cumsum()*.15
    v *= 1+rng.uniform(.0,.24)*np.sin(elapsed/rng.uniform(7.,80.))
    early = rng.random()<.14
    if early:
        v *= np.clip((600-t-rng.uniform(0,40))/12.,0,1)
    latent = home+np.cumsum(v[:,None]*np.column_stack([np.cos(theta),np.sin(theta)]),axis=0)
    # Observation-level mix of independent and bursty switches. Multiple
    # receivers can report an unrelated second location for several seconds.
    foreign = home+rng.normal(0,rng.uniform(210,1250),2)
    phase = np.arange(600)//rng.integers(1,10)
    mask = rng.random(phase[-1]+1)[phase]<rng.uniform(.08,.58)
    if rng.random()<.4:
        mask[600-rng.integers(1,28):] = False
    obs = latent.copy()
    obs[mask] = foreign
    noise = rng.uniform(.2,13)
    obs += rng.standard_t(5,obs.shape)*noise
    obs += rng.normal(0,rng.uniform(0.,.7),obs.shape).cumsum(0)
    if rng.random()<.35:
        obs[rng.integers(0,600,10)] += rng.normal(0,380,(10,2))
    idx = np.flatnonzero(rng.random(600)<rng.uniform(.38,.99))
    hist = np.column_stack([idx,obs[idx]])
    # No future label affects the observation process.
    heading = theta[-1]+rng.uniform(-.003,.003)*dt+np.cumsum(rng.normal(0,.015,len(dt)))
    velocity = v[-1]*np.column_stack([np.cos(heading),np.sin(heading)])
    coast = latent[-1]+np.cumsum(velocity,axis=0)
    braking = np.clip((rng.uniform(5,100)-dt)/rng.uniform(4,30),0,1)
    stop = latent[-1]+np.cumsum(velocity*braking[:,None],axis=0)
    back = np.vstack([latent,coast])
    turn = rng.integers(0,60)
    leg = (600+turn-np.maximum(0.,dt-turn)*rng.uniform(.65,1.3)).astype(int)
    returned = np.where((dt<turn)[:,None],coast,back[leg])
    static = home+rng.normal(0.,noise,(300,2))
    return hist,np.stack([coast,stop,returned,static])


def setup():
    global cfg
    cfg = load_config(RC32)
    if not cfg.get("transfer.loaded"):
        raise ValueError("expected complete RC3.2")


def capture(i):
    hist,labels = scene(FIRST_SEED+i)
    ds = history("28_0855",{"target":hist},600)
    record = {}
    run = TrackEngine(ds,cfg).predict(ds.origin_utc,ambiguity_log=record)
    if run["diagnostics"].get("runtime_fallbacks"):
        raise ValueError(run["warnings"])
    if record:
        return (*record["target"],labels)


def prepare(out,count,workers):
    if not 1000<=count<=100000:
        raise ValueError("expected 1000 to 100000 histories")
    setup()
    out.mkdir(exist_ok=False,parents=True)
    parts = {}
    shard = []
    with Pool(workers,initializer=setup) as pool:
        for i,row in enumerate(pool.imap(capture,range(count),chunksize=20),1):
            if row is not None:
                shard.append(row)
            if i%1000==0 or i==count:
                hist,ref,base,method,truth = zip(*shard)
                path = out/f"hist_{i:06d}.npz"
                np.savez(path,history=np.concatenate(hist),ends=np.cumsum(list(map(len,hist))),
                         reference=np.stack(ref),base=np.stack(base),method=np.asarray(method),
                         truth=np.stack(truth))
                parts[path.name] = sha256_file(path)
                shard.clear()
                print(i,flush=True)
    write_json(out/"manifest.json",dict(count=count,seed=FIRST_SEED,reference=sha256_file(RC32),
                                       shards=parts))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--count",type=int,default=30000)
    parser.add_argument("--workers",type=int,default=8)
    prepare(**vars(parser.parse_args()))
