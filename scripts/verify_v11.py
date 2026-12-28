"""Paired V1.0 / V1.1 checks. Use separate output paths for each suite."""
import argparse
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from train_v11 import REFERENCE, FIRST_SEED
from train_rc2 import FIRST_SEED as RC2_SEED
from prepare_rc3 import FIRST_SEED as RC3_SEED
from prepare_rc31 import FIRST_SEED as RC31_SEED, CONFLICT_SEED, VARIED_SEED
from train_departure import SEED as DEPARTURE_SEED
from prepare_ambiguity import FIRST_SEED as AMBIGUITY_SEED
from train_periodic import FIRST_SEED as DRIFT_SEED
from train_selectors import (TrackEngine, data_groups, history, load_config, read_json,
                             sha256_file, write_json)
from train_motion import simulate
from train_v1 import TEST, scores
from validate_selectors import evaluate_pair
from rehearse_v1 import rehearse
from stress_v1 import stress
from verify_v1 import stats

TRANSFER = ("curved", "intermittent", "varying_speed", "shuttle")
CHALLENGE = ("slalom", "hairpin", "spiral", "late_change")
BENDS = ("uneven_turn", "changing_turn")
CONFLICTS = ("fixed_site","site_move","mixed_fixes","mobile_source")
DEPARTURES = ("coast","brake","reverse","false_exit")


def departure_trial(seed,family):
    """Unseen, irregular paths with correlated noise and recurring interference."""
    rng = np.random.default_rng(seed)
    t = np.arange(900.)
    travel = np.maximum(t-rng.uniform(455,565),0.)
    if family=="brake":
        travel = np.minimum(travel,travel[rng.integers(593,641)])
    elif family=="reverse":
        turn = travel[rng.integers(598,651)]
        travel = np.maximum(0.,turn-abs(travel-turn))
    v = rng.uniform(4,21)
    direction = rng.uniform(-np.pi,np.pi)
    along = np.array([np.cos(direction),np.sin(direction)])
    side = np.array([-along[1],along[0]])
    truth = v*travel[:,None]*along+rng.uniform(0,85)*np.sin(travel[:,None]/rng.uniform(9,55))*side
    idx = np.flatnonzero(rng.random(600)<rng.uniform(.60,.97))
    obs = truth[idx].copy()
    wrong = (idx+rng.integers(30))%rng.integers(9,27)<rng.integers(2,8)
    obs[wrong] = rng.normal(0,620,2)
    obs += np.cumsum(rng.normal(0,.45,obs.shape),axis=0)+rng.standard_t(5,obs.shape)*4.
    if family=="false_exit":
        truth[:] = 0.
    return np.vstack([np.column_stack([idx,obs]),np.column_stack([t[600:],truth[600:]])])


def conflict_trial(seed,family):
    """New switch sequences, including real departures and clean future labels."""
    rng = np.random.default_rng(seed)
    t = np.arange(900.)
    angle = rng.uniform(-np.pi,np.pi)
    direction = np.array([np.cos(angle),np.sin(angle)])
    offset = rng.uniform(300,1300)*direction
    alt = np.array([-offset[1],offset[0]])*rng.uniform(.5,1.25)
    truth = np.zeros((900,2))
    if family=="site_move":
        truth[t>=rng.integers(400,600)] = alt
    if family=="mobile_source":
        truth = np.maximum(t-rng.integers(250,540),0)[:,None]*rng.uniform(2,10)*direction
    # Unrelated sites recur with random burst lengths and uneven gaps.
    obs = truth.copy()
    i = int(rng.integers(0,100))
    end = 900 if family=="mixed_fixes" else 600
    while i<end:
        length = rng.integers(1,7)
        obs[i:min(end,i+length)] = offset if rng.random()<.8 else alt
        i += length+rng.integers(1,12)
    if rng.random()<.5:
        obs[600-rng.integers(2,8):600] = offset
    obs[:600] += rng.normal(0,rng.uniform(.2,12.),(600,2))
    idx = np.r_[np.flatnonzero(rng.random(600)>.12),np.arange(600,900)]
    return np.column_stack([t[idx],obs[idx]])


def challenge(seed,family):
    """Independent route stress cases with clustered errors and delayed fixes."""
    rng = np.random.default_rng(seed)
    t = np.arange(900.)
    rate = rng.uniform(3,18)
    phase = rng.uniform(0,2*np.pi)
    theta = np.full(900,phase)
    if family=="slalom":
        theta += rng.uniform(.5,1.5)*np.sin(t/rng.uniform(9,45))
    elif family=="hairpin":
        leg = rng.uniform(100,230)
        phase_t = (t + rng.uniform(0,leg))/leg
        theta += np.pi*(np.floor(phase_t)+np.clip((phase_t%1-.85)/.15,0,1))
    elif family=="spiral":
        theta += np.cumsum(np.linspace(.05,.009,len(t))*rng.uniform(.7,1.5))
    elif family in BENDS:
        # Turn rates oscillate independently of speed, with no linear ramp.
        rate *= 1+rng.uniform(.05,.35)*np.sin(t/rng.uniform(25,130)+phase)
        direction = rng.choice([-1,1])
        rate0 = rng.uniform(.014,.053)
        change = rng.uniform(.08,.35) if family=="uneven_turn" else rng.uniform(.5,1.5)
        theta += direction*np.cumsum(rate0*(1+change*np.cos(t/rng.uniform(40,180)+phase)))
    elif family=="late_change":
        # The future change is not identifiable from the history.
        theta += rng.uniform(1.2,3.1)*np.clip((t-rng.integers(600,680))/12.,0,1)
    else:
        raise ValueError(family)
    truth = np.cumsum(np.asarray(rate).reshape(-1,1)*np.column_stack([np.cos(theta),np.sin(theta)]),axis=0)
    idx = np.arange(0,600-rng.integers(0,90))
    idx = idx[rng.random(len(idx)) < rng.uniform(.1,.6)]
    obs = truth[idx]+rng.standard_t(4,(len(idx),2))*6.
    start = rng.integers(300,570)
    obs[(idx>=start)&(idx<start+15)] += rng.normal(0,500,2)
    return np.vstack([np.column_stack([idx,obs]),np.column_stack([t[600:],truth[600:]])])


def transfer(seed, family):
    """Different movement and measurement process from train_motion.simulate."""
    rng = np.random.default_rng(seed)
    t = np.arange(900.)
    heading = rng.uniform(-np.pi,np.pi)
    rate = rng.uniform(2,19)
    speed = np.full_like(t, rate)
    if family == "curved":
        heading += np.cumsum(np.repeat(rng.normal(0,.024,30),30))
    elif family == "intermittent":
        phase = rng.uniform(0,1)
        speed[(phase+t/rng.uniform(70,250)) % 1 < rng.uniform(.15,.65)] = 0
        heading += np.repeat(np.cumsum(rng.normal(0,.6,6)),150)
    elif family == "varying_speed":
        speed *= 1+.55*np.sin(t/rng.uniform(20,110)+heading)
    elif family == "shuttle":
        speed *= np.sign(np.sin((t+rng.uniform(0,200))*np.pi/rng.uniform(60,300)))
    else:
        raise ValueError(family)
    true = np.cumsum(np.column_stack([speed*np.cos(heading),speed*np.sin(heading)]), axis=0)
    # Correlated noise, variable sampling, consecutive misassignments and outages.
    idx = np.cumsum(rng.integers(1,8,600))
    idx = idx[idx < 600-rng.choice([0,0,0,15,45])]
    bias = np.cumsum(rng.normal(0,.5,(len(idx),2)),axis=0)
    obs = true[idx] + bias + rng.normal(0,rng.uniform(.1,12),(len(idx),2))
    wrong = (idx % 90) < rng.integers(0,20)
    obs[wrong] = true[0]+rng.normal(0,300,2)+rng.normal(0,3,(wrong.sum(),2))
    return np.vstack([np.column_stack([idx,obs]),np.column_stack([t[600:],true[600:]])])


def load_pair(candidate, reference=REFERENCE):
    pair = [load_config(p) for p in (reference, candidate)]
    if not all(c.get("selectors.loaded") for c in pair) or not pair[1].get("refinement.loaded"):
        raise ValueError("unverified or missing trajectory weights")
    if pair[0].get("selectors.sha256") != pair[1].get("selectors.sha256"):
        raise ValueError("mismatched V1.0 weights")
    if any(c.get(f"{stage}.warning") for c in pair
           for stage in ("refinement","near_term","recovery","correction","transfer","resolution","utility")):
        raise ValueError("unavailable correction model")
    if (pair[1].get("engine_version","").endswith("rc3.4") or pair[1].get("service.competition")) and not pair[1].get("utility.loaded"):
        raise ValueError("missing utility model")
    if pair[1].get("utility.loaded") and pair[0].get("resolution.loaded") and (
            pair[0].get("resolution.sha256") != pair[1].get("resolution.sha256")):
        raise ValueError("RC3.4 requires the same RC3.3 weights")
    if pair[1].get("resolution.loaded") and pair[0].get("transfer.loaded") and (
            pair[0].get("transfer.sha256") != pair[1].get("transfer.sha256")):
        raise ValueError("RC3.3 requires the same RC3.2 weights")
    if pair[1].get("transfer.loaded") and pair[0].get("correction.loaded") and (
            pair[0].get("correction.sha256") != pair[1].get("correction.sha256")):
        raise ValueError("RC3.2 requires the same RC3.1 weights")
    if pair[1].get("correction.loaded") and pair[0].get("recovery.loaded") and (
            pair[0].get("recovery.sha256") != pair[1].get("recovery.sha256")):
        raise ValueError("RC3.1 requires the same RC3 weights")
    if pair[1].get("recovery.loaded") and pair[0].get("near_term.loaded") and (
            pair[0].get("near_term.sha256") != pair[1].get("near_term.sha256")):
        raise ValueError("RC3 must use the same RC2 weights as the reference")
    if pair[0].get("refinement.loaded") and (
            not pair[1].get("near_term.loaded") or
            pair[0].get("refinement.sha256") != pair[1].get("refinement.sha256")):
        raise ValueError("RC2 must use the same RC1 weights as the reference")
    return pair


def setup(candidate, reference):
    global configs
    configs = load_pair(candidate,reference)


def example(job):
    seed, family = job
    if family in DEPARTURES:
        seq = departure_trial(seed,family)
    elif family in CONFLICTS:
        seq = conflict_trial(seed,family)
    elif family in CHALLENGE+BENDS:
        seq = challenge(seed,family)
    elif family.startswith("outage_"):
        gap = int(family.split("_")[1])
        seq = transfer(seed,TRANSFER[(seed//4)%len(TRANSFER)])
        seq = seq[(seq[:,0]<600-gap)|(seq[:,0]>=600)]
    else:
        seq = (transfer if family in TRANSFER else simulate)(seed, family)
    ds = history("28_0855", {"sim":seq}, 600)
    target = seq[seq[:,0] >= 600].copy()
    target[:,0] -= 600
    pair = []
    for cfg in configs:
        result = TrackEngine(ds,cfg).predict(ds.origin_utc)
        if result["warnings"] or len(result["tracks"]) != 1:
            raise ValueError(result["warnings"])
        track = result["tracks"][0]
        pair.append(track_score(track, target))
    return family, pair


def track_score(track, target):
    if track is None:
        return 0.
    start = track.get("origin_estimate",track["last_observed"])
    path = np.array([[p["east_m"],p["north_m"]] for p in [start,*track["points"]]])
    if (path.shape != (61,2) or not np.isfinite(path).all()
            or np.linalg.norm(np.diff(path,axis=0),axis=1).max() > 250.00001):
        raise ValueError("invalid path or speed")
    return 5*scores(path[:1], path[1:], target).mean()


def rolling(data, pair, output, outages=False):
    """Sensitivity to the cutoff. The same trajectories recur across cutoffs."""
    groups = defaultdict(list)
    for _, key, part, _, _, tracks in data_groups(data):
        if part == "train" or not tracks:
            continue
        for label in (range(60,241,60) if outages else range(360,601,60)):
            cut, gap = (600, label) if outages else (label, 0)
            observed = {k:a[a[:,0] < cut-gap] for k,a in tracks.items()}
            ds = history(key, observed, cut)
            forecasts = []
            for cfg in pair:
                result = TrackEngine(ds,cfg).predict(ds.origin_utc)
                if result["diagnostics"].get("runtime_fallbacks"):
                    raise ValueError(result["warnings"])
                forecasts.append({r["trajectory_id"]:r for r in result["tracks"]})
            for name, seq in tracks.items():
                target = seq[(seq[:,0]>=cut) & (seq[:,0]<cut+300)].copy()
                if not len(target):
                    continue
                target[:,0] -= cut
                groups[str(label)].append([track_score(d.get(name),target) for d in forecasts])
    summary = {k:stats(groups[k]) for k in sorted(groups)}
    write_json(output, summary)
    print(summary)


def evaluate(candidate, data, output, suite, seed, per_family, workers, split, reference=REFERENCE):
    if output.exists():
        raise FileExistsError(output)
    pair = load_pair(candidate,reference)
    if split:
        meta = read_json(split)
        if (sha256_file(candidate) != meta["config_sha256"]
                or sha256_file(reference) != meta["reference"]):
            raise ValueError("config changed since fitting")
        for name, digest in meta["inputs"].items():
            if sha256_file(data/name) != digest:
                raise ValueError(f"changed source {name}")
    if suite == "replay":
        return evaluate_pair(data,pair,output)
    if suite in ("rolling","outages"):
        return rolling(data,pair,output,outages=suite=="outages")
    if suite in ("stress","rehearsal"):
        return (stress if suite=="stress" else rehearse)(data,output,reference,candidate)
    families = TRANSFER if suite == "transfer" else TEST
    if suite == "gaps":
        families = tuple(f"outage_{n}" for n in range(60,241,60))
    if suite == "challenge":
        families = CHALLENGE
    if suite == "bends":
        families = BENDS
    if suite == "conflicts":
        families = CONFLICTS
    if suite == "departures":
        families = DEPARTURES
    count = per_family*len(families)
    # Include the V1 training stream and the separate noise generators in RC1 and RC2.
    reserved = (2000000, FIRST_SEED, FIRST_SEED+1000000, RC2_SEED, RC2_SEED+1000000,
                RC3_SEED, RC3_SEED+1000000, RC31_SEED, RC31_SEED+1000000, CONFLICT_SEED, VARIED_SEED,
                DEPARTURE_SEED, AMBIGUITY_SEED, DRIFT_SEED)
    if per_family < 1 or seed < 0 or any(
            seed < first+100000 and seed+count > first for first in reserved):
        raise ValueError("invalid simulation count or overlap with training seeds")
    groups = defaultdict(list)
    jobs = [(seed+i, families[i%len(families)]) for i in range(count)]
    with Pool(workers, initializer=setup, initargs=(candidate,reference)) as pool:
        for family, row in pool.imap(example,jobs,chunksize=10):
            groups[family].append(row)
    groups["all"] = sum(groups.values(),[])
    summary = {k:stats(v) for k,v in groups.items()}
    # Paired resampling within each simulated family, not across RTK timestamps.
    rng = np.random.default_rng(110)
    means = []
    for family in families:
        diff = np.diff(groups[family], axis=1).ravel()
        means.append(rng.choice(diff,(2000,len(diff))).mean(1))
    ci = np.percentile(np.mean(means,axis=0),[2.5,97.5]).tolist()
    write_json(output,dict(seed=seed, suite=suite, metrics=summary, delta_ci95=ci,
                           reference=pair[0].get("engine_version"),candidate=pair[1].get("engine_version"),
                           sha256=pair[1].get("utility.sha256") or pair[1].get("resolution.sha256")
                           or pair[1].get("transfer.sha256")
                           or pair[1].get("correction.sha256")
                           or pair[1].get("recovery.sha256")
                           or pair[1].get("near_term.sha256")
                           or pair[1].get("refinement.sha256")))
    print(summary["all"],"paired CI",ci)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate",type=Path,default=REFERENCE.with_name("challenger_v11.json"))
    ap.add_argument("--reference",type=Path,default=REFERENCE)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--split",type=Path)
    ap.add_argument("--suite",choices=("replay","rolling","stress","rehearsal","simulation","transfer",
                                       "outages","gaps","challenge","bends","conflicts","departures"),required=True)
    ap.add_argument("--seed",type=int,default=15000000)
    ap.add_argument("--per-family",type=int,default=200)
    ap.add_argument("--workers",type=int,default=6)
    evaluate(**vars(ap.parse_args()))
