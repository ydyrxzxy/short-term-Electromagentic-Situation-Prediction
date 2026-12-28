"""Matched replays for natural histories, corruption and single-device transfer."""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import stress_resolution as stress
from ctp3.engines.short_window import duty_forecast, field_forecast
from ctp3.engines.utility import guarded, validate
from train_receiver import performance, summarize
from train_selectors import read_json, sha256_file, write_json
from train_utility import RC33, read_rows
from verify_v11 import load_pair


def setup(candidate,models):
    global isolated
    previous,new = load_pair(candidate,RC33)
    base,_ = load_pair(candidate,stress.V1)
    if not new.get("utility.loaded"):
        raise ValueError("missing utility weights")
    stress.configs = base,previous,new
    isolated = models


def transfer(h,field,other):
    # Use a raw predictor with no earlier learned receiver corrections.
    model = isolated[other]["field" if field else "occupancy"]
    paths = []
    failures,warnings = [],[]
    for row in h:
        known = np.isfinite(row)
        y,t = row[known],np.arange(-9,1)[known]
        raw = field_forecast(y) if field else duty_forecast(y,times=t)
        value = guarded(y,t,raw,raw,model,field,"test",warnings,failures)
        paths.append([raw[0],value[0]])
    if failures:
        raise ValueError(warnings[:1])
    return np.array(paths)


def audit(job):
    rows,field,case,seed = job
    history = stress.perturb(rows[:,7:17],field,case,seed)
    # Do not mix unrelated times into a simultaneous snapshot prior.
    single = np.isfinite(history).sum(1)==1
    paths = np.empty((len(history),3,5))
    if not single.all():
        paths[~single] = stress.forecast(history[~single],field)
    for i in np.flatnonzero(single):
        paths[i] = stress.forecast(history[i:i+1],field)[0]
    values = performance(paths,rows[:,None,17:],field)
    if case=="clean" and isolated:
        extra = np.empty((len(rows),2,5))
        for rx in (1,2):
            sel = rows[:,1]==rx
            if sel.any():
                extra[sel] = transfer(history[sel],field,3-rx)
        values = np.concatenate([values,performance(extra,rows[:,None,17:],field)],axis=1)
    return values


def summary(a):
    record = summarize(a[:,:3])
    record.update(wins_v1=int((a[:,2,0]>a[:,0,0]+1.e-8).sum()),
                  losses_v1=int((a[:,2,0]<a[:,0,0]-1.e-8).sum()))
    if a.shape[1]==5:
        record["cross"] = summarize(a[:,3:])
    return record


def verify(cache,candidate,out,workers,source1,source2):
    if out.exists():
        raise FileExistsError(out)
    models = {}
    if source1 or source2:
        for rx,d in enumerate((source1,source2),1):
            if d is None:
                raise ValueError("provide both single-receiver models")
            meta = read_json(d/"training.json")
            if (meta["receiver"]!=rx or meta["days"]!=[27,28] or meta["extra"]
                    or meta["sha256"]!=sha256_file(d/"radio.json")):
                raise ValueError("invalid receiver exclusion")
            models[rx] = read_json(d/"radio.json")
            for task in ("field","occupancy"):
                validate(models[rx][task],task=="field")
    setup(candidate,models)
    seed = 358000000
    label = "match" if stress.configs[-1].get("service.competition") else "rc34"
    report = dict(columns=["v1","rc33",label],cross=["untrained","opposite_receiver_only"],
                  day=29,candidate=sha256_file(candidate),cache=sha256_file(cache/"manifest.json"),
                  seed=seed,groups={})
    with Pool(workers,initializer=setup,initargs=(candidate,models)) as pool:
        for field in (True,False):
            rows = read_rows(cache,[29],field)
            train = read_rows(cache,[27,28],field)
            for band in range(1 if field else 2):
                group = "field" if field else ("band" if band else "channel")
                use = rows[(rows[:,3]==band)&(rows[:,6]%15==0)]
                known = np.isfinite(use[:,7:17]).sum(1)
                complete = use[known==10]
                result = {}
                for j,case in enumerate(stress.CASES):
                    obs = use if case=="clean" else complete
                    jobs = [(obs[i:i+96],field,case,seed+j*10000+i) for i in range(0,len(obs),96)]
                    a = np.vstack(pool.map(audit,jobs,chunksize=1))
                    if case=="clean":
                        full = known==10
                        swing = np.nanmax(use[:,7:17],1)-np.nanmin(use[:,7:17],1)
                        seen = train[train[:,3]==band]
                        count = np.isfinite(seen[:,7:17]).sum(1)
                        new = ~np.isin(use[:,4],seen[count>=2,4])
                        prior_new = ~np.isin(use[:,4],seen[count==10,4])
                        tests = {"all":known>0,"full":full,"partial":~full,
                                 "one":known==1,"1_3":known<=3,"4_6":(known>=4)&(known<=6),
                                 "7_9":(known>=7)&(known<=9),"new_center":new,"new_full":new&full,
                                 "new_vs_complete_training":prior_new&full,
                                 "dynamic":full&(swing>(3. if field else 10.))}
                        for rx in (1,2):
                            for key in ("full","partial"):
                                tests[f"rx{rx}_{key}"] = (use[:,1]==rx)&tests[key]
                        result.update({name:summary(a[sel]) for name,sel in tests.items() if sel.any()})
                        result["by_minute"] = {str(int(m)):summary(a[use[:,6]==m])
                                               for m in np.unique(use[:,6])}
                    else:
                        result[case] = summary(a)
                report["groups"][group] = result
                for name in ("full","partial","1_3","4_6","7_9","dynamic","noise","spike","missing","stale"):
                    print(group,name,result[name]["n"],np.round(result[name]["score"],5),
                          np.round(result[name]["mae"],4),flush=True)
    write_json(out,report)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("cache","candidate","out","source1","source2"):
        ap.add_argument("--"+name,type=Path,required=not name.startswith("source"))
    ap.add_argument("--workers",type=int,default=8)
    verify(**vars(ap.parse_args()))
