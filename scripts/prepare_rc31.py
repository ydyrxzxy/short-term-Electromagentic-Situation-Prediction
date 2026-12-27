"""Cache RC3 forecasts on changing turns and switched receivers, without test labels."""
import argparse
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from prepare_rc3 import save, dynamic
from train_motion import simulate
from train_v1 import TRAIN
from train_selectors import (CONFIG, TrackEngine, data_groups, history, load_config,
                             read_json, sha256_file, write_json)

REFERENCE = CONFIG.with_name("challenger_rc3.json")
FIRST_SEED = 101000000
CONFLICT_SEED = 103000000
VARIED_SEED = 104000000


def setup():
    global cfg
    cfg = load_config(REFERENCE)
    if not cfg.get("recovery.loaded") or cfg.get("correction.loaded"):
        raise ValueError("verified RC3 required")


def capture(key,series,cut,gap):
    observed = {k:r[r[:,0]<cut-gap] for k,r in series.items()}
    ds = history(key,observed,cut)
    log = {}
    result = TrackEngine(ds,cfg).predict(ds.origin_utc,correction_log=log)
    if result["diagnostics"].get("runtime_fallbacks"):
        raise ValueError(result["warnings"])
    for k,(past,anchor,base,basis) in log.items():
        r = series[k]
        truth = r[(r[:,0]>=cut)&(r[:,0]<cut+300)].copy()
        truth[:,0] -= cut
        if (len(truth)>=150 and truth[0,0]<=20 and truth[-1,0]>=275
                and np.diff(truth[:,0]).max()<=35):
            yield past,np.vstack([anchor,base]),basis,truth,key+"_"+k


def curved(rng):
    t = np.arange(900.)
    # Independent random smooth knots for speed and angular velocity.
    knots = np.arange(0,1100,rng.integers(45,220))
    rate = rng.uniform(.009,.058)*rng.choice([-1.,1.])
    changes = rng.uniform(.05,1.35)
    turn = rate*np.interp(t,knots,1+rng.uniform(-changes,changes,len(knots)))
    v = rng.uniform(2.,17.)*np.interp(t,knots,rng.uniform(.6,1.4,len(knots)))
    theta = rng.uniform(0.,2*np.pi)+np.cumsum(turn)
    xy = np.cumsum(v[:,None]*np.column_stack([np.cos(theta),np.sin(theta)]),axis=0)
    idx = np.flatnonzero(rng.random(600)<rng.uniform(.12,.95))
    obs = xy[idx]+rng.normal(0,rng.uniform(.1,13.),(len(idx),2))
    for _ in range(rng.integers(5)):
        at = rng.integers(30,590)
        obs[(idx>=at)&(idx<at+rng.integers(1,22))] += rng.normal(0,400,2)
    return np.vstack([np.column_stack([idx,obs]),np.column_stack([t[600:],xy[600:]])])


def switches(rng,frequent=False):
    t = np.arange(900.)
    n = rng.integers(2,5)
    loc = rng.normal(0,rng.uniform(160,900),(n,2))
    ids = np.zeros(900,int)
    if rng.random()<.45:
        # Include true site changes, including changes near the cutoff.
        ids[rng.integers(180,720):] = 1
    runs = rng.integers(1,4 if frequent else 12)
    groups = np.arange(900)//runs
    mask = rng.random(groups[-1]+1)[groups]<rng.uniform(.10,.65)
    ids[mask] = rng.integers(0,n,groups[-1]+1)[groups[mask]]
    pos = loc[ids]+rng.normal(0,rng.uniform(.1,15),(900,2))
    if frequent and rng.random()<.7:
        # A short foreign burst immediately before the cutoff. Neither the
        # future position nor its receiver identity selects these corruptions.
        start = 600-rng.integers(2,9)
        pos[start:600] = loc[rng.integers(1,n)]+rng.normal(0,5,(600-start,2))
    idx = np.r_[np.flatnonzero(rng.random(600)<rng.uniform(.45,1)),np.arange(600,900)]
    return np.column_stack([t[idx],pos[idx]])


def sample(i):
    rng = np.random.default_rng(FIRST_SEED+i)
    if i%4<2:
        seq = curved(rng)
    elif i%4==2:
        seq = switches(rng)
    elif i%8==3:
        seq = simulate(FIRST_SEED+i+1000000,TRAIN[(i//8)%len(TRAIN)])
    else:
        seq = dynamic(rng,(i//8)%5)
    gap = int(rng.choice([0,0,0,0,0,10,20,40,60,90,150]))
    return next(capture("28_0855",{"sim":seq},600,gap),None)


def frequent_sample(i):
    rng = np.random.default_rng(CONFLICT_SEED+i)
    return next(capture("28_0855",{"sim":switches(rng,True)},600,0),None)


def varied_sample(i):
    """Sparse ambiguous stops, changing curvature, and eccentric circuits."""
    rng = np.random.default_rng(VARIED_SEED+i)
    t = np.arange(900.)
    if i%3==0:
        seq = switches(rng,True)
        stride = rng.integers(2,7)
        before = seq[seq[:,0]<600][::stride]
        seq = np.vstack([before,seq[seq[:,0]>=600]])
        gap = 0
    else:
        speed = rng.uniform(2.,18.)
        if i%3==1:
            changes = np.cumsum(rng.integers(10,95,100))
            rate = rng.normal(rng.uniform(-.018,.018),rng.uniform(.008,.05),101)
            angle = np.cumsum(rate[np.searchsorted(changes,t)])
            xy = np.cumsum(speed*np.column_stack([np.cos(angle),np.sin(angle)]),axis=0)
        else:
            rate = rng.uniform(.01,.055)*rng.choice([-1.,1.])
            angle = rate*t+rng.uniform(0.,2*np.pi)
            xy = speed/abs(rate)*np.column_stack([np.cos(angle),rng.uniform(.2,1.)*np.sin(angle)])
        idx = np.flatnonzero(rng.random(600)<rng.uniform(.1,.6))
        obs = xy[idx]+rng.normal(0,rng.uniform(.1,15.),(len(idx),2))
        mask = idx%rng.integers(50,140)<rng.integers(0,18)
        obs[mask] = rng.normal(0,450,2)+rng.normal(0,4,(mask.sum(),2))
        seq = np.vstack([np.column_stack([idx,obs]),np.column_stack([t[600:],xy[600:]])])
        gap = int(rng.choice([0,0,0,20,45,90]))
    return next(capture("28_0855",{"sim":seq},600,gap),None)


def extra_conflicts(out,workers,count,varied=False):
    if not 1000<=count<=100000:
        raise ValueError("expected 1000 to 100000 simulations")
    setup()
    out.mkdir(exist_ok=False,parents=True)
    batch = []
    with Pool(workers,initializer=setup) as pool:
        sample_fn = varied_sample if varied else frequent_sample
        for i,row in enumerate(pool.imap(sample_fn,range(count),chunksize=10),1):
            if row is not None:
                batch.append(row)
            if i%1000==0 or i==count:
                save(out/f"conflicts_{i:06d}.npz",batch)
                batch = []
                print(i,flush=True)
    seed = VARIED_SEED if varied else CONFLICT_SEED
    write_json(out/"manifest.json",dict(reference=sha256_file(REFERENCE),first_seed=seed,
               simulated=count,shards={p.name:sha256_file(p) for p in sorted(out.glob("*.npz"))}))


def prepare(data,run,out,workers,count):
    if not 1000<=count<=100000:
        raise ValueError("expected 1000 to 100000 simulated histories")
    setup()
    m = read_json(run/"split.json")
    if sha256_file(REFERENCE)!=m["config_sha256"]:
        raise ValueError("RC3 configuration changed")
    for f,digest in m["inputs"].items():
        if sha256_file(data/f)!=digest:
            raise ValueError("input changed")
    out.mkdir(exist_ok=False,parents=True)
    batch = []
    with Pool(workers,initializer=setup) as pool:
        for i,row in enumerate(pool.imap(sample,range(count),chunksize=10),1):
            if row is not None:
                batch.append(row)
            if i%1000==0 or i==count:
                save(out/f"sim_{i:06d}.npz",batch)
                batch = []
                print(i,flush=True)
    for _,key,part,_,_,series in data_groups(data):
        if part!="train" or not series:
            continue
        for cut in range(300,601,15):
            for gap in (0,30,90):
                batch.extend(capture(key,series,cut,gap))
    save(out/"train.npz",batch)
    write_json(out/"manifest.json",dict(reference=m["config_sha256"],inputs=m["inputs"],
               real_windows=len(batch),first_seed=FIRST_SEED,simulated=count,
               shards={p.name:sha256_file(p) for p in sorted(out.glob("*.npz"))}))
    print("complete",len(batch))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for opt in ("data","run","out"):
        ap.add_argument("--"+opt,type=Path,required=True)
    ap.add_argument("--count",type=int,default=24000)
    ap.add_argument("--workers",type=int,default=8)
    extra = ap.add_mutually_exclusive_group()
    extra.add_argument("--conflicts",action="store_true")
    extra.add_argument("--varied",action="store_true")
    args=ap.parse_args()
    if args.conflicts or args.varied:
        extra_conflicts(args.out,args.workers,args.count,args.varied)
    else:
        prepare(args.data,args.run,args.out,args.workers,args.count)
