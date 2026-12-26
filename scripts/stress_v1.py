"""Development stress checks, paired by source. Perturb only the pre-origin data."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from train_selectors import CONFIG, TrackEngine, data_groups, history, load_config, write_json
from train_v1 import scores
from verify_v1 import stats


def stress(data, output, reference=CONFIG, candidate=CONFIG.with_name("official_pipeline.json")):
    if output.exists():
        raise FileExistsError(output)
    configs = [load_config(p) for p in (reference, candidate)]
    if not configs[1].get("selectors.loaded"):
        raise ValueError("missing release weights")
    summary = defaultdict(list)
    rng = np.random.default_rng(100)
    # Separate RNG keeps the original seven paired scenarios reproducible.
    terminal_rng = np.random.default_rng(101)
    for label,key,part,_,_,tracks in data_groups(data):
        if not tracks or part=="train":
            continue
        for scenario,cut in (("original",600),("early",480),("random_loss",600),("stale",600),
                             ("noise",600),("spikes",600),("sparse",600),("terminal_jump",600)):
            histories = {}
            for name,seq in tracks.items():
                a = seq[seq[:,0]<cut].copy()
                if scenario=="random_loss":
                    a = a[rng.random(len(a))>.3]
                elif scenario=="stale":
                    a = a[a[:,0]<cut-60]
                elif scenario=="noise":
                    a[:,1:] += rng.normal(0,10,(len(a),2))
                elif scenario=="spikes":
                    bad = rng.random(len(a))<.04
                    a[bad,1:] += rng.normal(0,300,(sum(bad),2))
                elif scenario=="sparse":
                    a = a[::10]
                elif scenario=="terminal_jump" and len(a):
                    theta = terminal_rng.uniform(0, 2*np.pi)
                    a[-1,1:] += 800*np.array([np.cos(theta),np.sin(theta)])
                histories[name] = a
            ds = history(key, histories, cut)
            pair = []
            for cfg in configs:
                result = TrackEngine(ds,cfg).predict(ds.origin_utc)
                if any("unavailable" in msg for msg in result["warnings"]):
                    raise ValueError(result["warnings"])
                pair.append({r["trajectory_id"]:np.array([[p["east_m"],p["north_m"]]
                             for p in [r.get("origin_estimate",r["last_observed"]),*r["points"]]])
                             for r in result["tracks"]})
            for name,seq in tracks.items():
                truth=seq[(seq[:,0]>=cut)&(seq[:,0]<cut+300)].copy()
                if not len(truth):
                    continue
                truth[:,0]-=cut
                summary[scenario].append([5*scores(d[name][:1],d[name][1:],truth).mean()
                                          if name in d else 0. for d in pair])
    report={k:stats(rows) for k,rows in summary.items()}
    write_json(output,report)
    print(report)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    stress(**vars(ap.parse_args()))
