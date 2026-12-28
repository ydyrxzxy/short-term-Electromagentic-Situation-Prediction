"""Learn when a drift plus periodic residual beats a frozen RC3.3 trajectory."""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from train_selectors import TrackEngine, history, load_config, sha256_file, write_json, CONFIG
from train_motion import serialize
from train_v1 import scores
from ctp3.engines.periodic_drift import proposal

RC33 = CONFIG.with_name("challenger_rc33.json")
FIRST_SEED = 321000000


def simulate(seed):
    """Rotated periodic, drifting and discontinuous histories with outliers."""
    rng = np.random.default_rng(seed)
    t = np.arange(900.)
    v = rng.uniform(.6,21.)
    period = np.exp(rng.uniform(np.log(42.),np.log(810.)))
    w = 2*np.pi/period
    phase = w*t+rng.uniform(-np.pi,np.pi)
    varied = rng.random()
    phase += np.cumsum(rng.normal(0.,varied**3*.1,len(t)))
    phase += rng.uniform(-1.,1.)*varied**2*np.sin(t/rng.uniform(20.,200.))
    side = rng.uniform(0.,1.)
    along = np.sqrt(1.-side**2)
    strength = rng.uniform(.15,1.2)
    angle = rng.uniform(-np.pi,np.pi)
    speed = v*(1.+strength*along*np.sin(phase))
    theta = angle+strength*side*np.cos(phase)
    theta += np.cumsum(rng.normal(0.,.064*rng.random()**4,len(t)))
    if rng.random()<.28:
        # Pause and restart, with correlated timing and irregular duty cycles.
        elapsed = (phase/(2*np.pi)) % 1
        speed[elapsed<rng.uniform(.15,.65)] = 0.
    if rng.random()<.45:
        change = int(rng.integers(90,865))
        u = np.clip((t-change)/rng.uniform(3.,80.),0,1)
        if rng.random()<.5:
            speed *= 1.-u*rng.choice([1.,1.,2.,.5])
        else:
            theta += u*rng.uniform(-3.,3.)
    points = np.cumsum(speed[:,None]*np.column_stack([np.cos(theta),np.sin(theta)]),0)
    track = points+rng.uniform(-2000.,2000.,2)
    gap = rng.choice([0,0,0,15,30,60,90,120,180,240])
    idx = np.flatnonzero(rng.random(600-gap)<rng.uniform(.09,.94))
    obs = track[idx]+rng.standard_t(5,(len(idx),2))*rng.uniform(.2,16.)
    obs += np.cumsum(rng.normal(0,rng.uniform(0.,1.5),obs.shape),axis=0)
    if rng.random()<.75:
        for _ in range(rng.integers(1,8)):
            use = abs(idx-rng.integers(0,600))<rng.uniform(2.,20.)
            if rng.random()<.5:
                obs[use] = track[0]+rng.normal(0.,500.,2)
            else:
                obs[use] += rng.normal(0.,350.,2)
    return np.column_stack((idx,obs)), np.column_stack((t[:300],track[600:]))


def setup():
    global previous
    previous = load_config(RC33)
    if not previous.get("resolution.loaded"):
        raise ValueError("missing RC3.3 weights")


def run(i):
    seq,target = simulate(FIRST_SEED+i)
    ds = history("28_0855",{"sim":seq},600)
    log = {}
    output = TrackEngine(ds,previous).predict(ds.origin_utc,ambiguity_log=log)
    if output["diagnostics"].get("runtime_fallbacks"):
        raise ValueError(output["warnings"])
    if not log:
        return None
    a = log["sim"][0]
    track = output["tracks"][0]
    start = track.get("origin_estimate",track["last_observed"])
    base = np.array([[p["east_m"],p["north_m"]] for p in [start,*track["points"]]])
    opt = proposal(a[:,0],a[:,1:],base,track["basis"],50.)
    if opt is None:
        return None
    x,path = opt
    def credit(p):
        return scores(p[:1],p[1:],target).mean()
    return i,x,credit(base),credit(path)


def build(count, workers, cache):
    if not 5000<=count<=100000 or cache.exists():
        raise ValueError("expected a fresh cache and 5000 to 100000 histories")
    setup()
    examples = []
    with Pool(workers,initializer=setup) as pool:
        for i,trial in enumerate(pool.imap(run,range(count),chunksize=32),1):
            if trial is not None:
                examples.append(trial)
            if i%2000==0:
                print(i,len(examples),flush=True)
    ids,x,ref,new = map(np.asarray,zip(*examples))
    np.savez(cache,ids=ids,x=x,ref=ref,new=new,count=count,seed=FIRST_SEED,reference=sha256_file(RC33))


def train(cache,out):
    from sklearn.ensemble import ExtraTreesRegressor
    with np.load(cache,allow_pickle=False) as z:
        if str(z["reference"])!=sha256_file(RC33) or int(z["seed"])!=FIRST_SEED:
            raise ValueError("mismatched trajectory stream")
        x,b,y,ids = z["x"],z["ref"],z["new"],z["ids"]
        count = int(z["count"])
    if len(x)<500 or not np.isfinite(x).all():
        raise ValueError("too few valid training examples")
    gain = y-b
    # Penalise deterioration twice. Fit a separate quality output for abstention.
    targets = np.column_stack([gain+np.minimum(gain,0.), y])
    hold = ids%5==0
    est = ExtraTreesRegressor(n_estimators=40,max_depth=8,min_samples_leaf=12,
                              max_features=.8,random_state=961,n_jobs=1)
    est.fit(x[~hold],targets[~hold])
    pred = est.predict(x[hold])
    trials = []
    for quality in (.65,.72,.80,.88):
        for margin in (.02,.06,.10,.15):
            apply = (pred[:,0]>margin)&(pred[:,1]>=quality)
            diff = np.where(apply,gain[hold],0.)
            loss = int((diff< -1.e-6).sum())
            if apply.sum()>=40 and loss<=.12*apply.sum():
                trials.append((diff.mean()+2.*np.minimum(diff,0.).mean(),margin,quality,
                               int(apply.sum()),loss,float(5*diff.mean())))
    if not trials or max(trials)[0]<=0:
        raise ValueError("unreliable drift correction")
    _,margin,quality,used,loss,delta = max(trials)
    est.fit(x,targets)
    model = dict(center=x.mean(0).tolist(),scale=np.maximum(x.std(0),.1).tolist(),
                 margin=margin,quality=quality,trees=[serialize(e.tree_) for e in est.estimators_])
    info = dict(reference=sha256_file(RC33),seed=FIRST_SEED,count=count,eligible=len(x),
                calibration=int(hold.sum()),selected=used,losses=loss,delta_eligible=delta,
                margin=margin,quality=quality)
    print(info)
    write_json(out,dict(model=model,training=info))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--count",type=int,default=48000)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if not args.cache.exists():
        build(args.count,args.workers,args.cache)
    train(args.cache,args.out)
