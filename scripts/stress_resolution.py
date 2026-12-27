"""Run the real prediction engines on identical perturbed receiver histories."""
import argparse
from datetime import datetime,timedelta,timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ctp3.config import load_config
from ctp3.engines.field import FieldEngine
from ctp3.engines.occupancy import OccupancyEngine
from ctp3.schema import CanonicalDataset,FieldRecord,OccupancyRecord,TargetCell
from prepare_ambiguity import RC32
from train_receiver import data,performance
from train_selectors import sha256_file,write_json
from verify_resolution import profile

V1 = RC32.with_name("official_pipeline.json")
CASES = ("clean","noise","spike","missing","stale")
EPOCH = datetime(2020,1,1,tzinfo=timezone.utc)


def setup(candidate):
    global configs
    configs = load_config(V1),load_config(RC32),profile(candidate)


def perturb(h,field,case,seed):
    rng = np.random.default_rng(seed)
    history = h.copy()
    if case=="noise":
        history += rng.normal(0.,.5 if field else 2.,h.shape)
    elif case=="spike":
        history[:,-1] += rng.choice([-1,1],len(h))*(6. if field else 15.)
    elif case=="missing":
        drop = rng.random((len(h),9)).argsort(1)[:,:2]
        history[np.arange(len(h))[:,None],drop] = np.nan
    elif case=="stale":
        history[:,-1] = np.nan
    elif case!="clean":
        raise ValueError("unknown perturbation")
    return history if field else np.clip(history,0.,100.)


def forecast(h,field):
    ds = CanonicalDataset(origin_utc=EPOCH)
    ids = [f"s{i:05d}" for i in range(len(h))]
    for name,row in zip(ids,h):
        if field:
            ds.target_cells.append(TargetCell(name,0.,0.))
        for j,v in enumerate(row):
            if not np.isfinite(v):
                continue
            ts = EPOCH+timedelta(minutes=j-9)
            if field:
                ds.field.append(FieldRecord(ts,name,0.,0.,v,"dBμV",v,"dBμV"))
            else:
                ds.occupancy.append(OccupancyRecord(ts,name,name,1.e8,2.e5,v))
    engine = FieldEngine if field else OccupancyEngine
    key,ident,value = ("cells","cell_id","p50") if field else ("sources","source","pct")
    paths = []
    for cfg in configs:
        result = engine(ds,cfg).predict(EPOCH)
        if result["diagnostics"].get("runtime_fallbacks"):
            raise ValueError(result["warnings"])
        blocks = []
        for block in result["blocks"]:
            by_name = {p[ident]:p[value] for p in block[key]}
            blocks.append([by_name[name] for name in ids])
        paths.append(np.array(blocks).T)
    values = np.stack(paths,1)
    if values.shape!=(len(h),3,5) or not np.isfinite(values).all():
        raise ValueError("bad output")
    return values


def audit(job):
    rows,field,case,seed = job
    history = perturb(rows[:,7:17],field,case,seed)
    paths = forecast(history,field)
    if case in ("stale","missing"):
        np.testing.assert_array_equal(paths[:,0],paths[:,1])
    if case=="clean" and field:
        # Same dB difference before and after a synthetic constant offset.
        # This check does not assert physical calibration.
        shifted = forecast(history-100.,field)+100.
        offset_error = np.max(abs(shifted-paths),axis=(0,2))
    else:
        offset_error = None
    return performance(paths,rows[:,None,17:],field),offset_error


def stress(cache,candidate,out,workers,seed,repeats):
    if out.exists():
        raise FileExistsError(out)
    if repeats<1:
        raise ValueError("at least one repeated missing-minute check required")
    report = dict(columns=["v1","rc32","rc33"],candidate=sha256_file(candidate),seed=seed,
                  cache=sha256_file(cache/"manifest.json"),day=29,groups={})
    report["missing_repeats"] = {}
    with Pool(workers,initializer=setup,initargs=(candidate,)) as pool:
        for field in (True,False):
            rows,_ = data(cache,[29],field)
            for band in range(1 if field else 2):
                use = rows[(rows[:,3]==band)&(rows[:,6]%15==0)]
                group = "field" if field else ("band" if band else "channel")
                cases = {}
                for j,case in enumerate(CASES):
                    jobs = [(use[i:i+128],field,case,seed+10000*j+i)
                            for i in range(0,len(use),128)]
                    results = pool.map(audit,jobs,chunksize=1)
                    metrics = np.concatenate([x for x,_ in results])
                    def summary(x):
                        return dict(n=len(x),score=x[:,:,0].mean(0).tolist(),
                                    mae=x[:,:,1].mean(0).tolist(),
                                    wins=int((x[:,2,0]>x[:,0,0]+1.e-8).sum()),
                                    losses=int((x[:,2,0]<x[:,0,0]-1.e-8).sum()))
                    cases[case] = dict(all=summary(metrics),
                                       rx1=summary(metrics[use[:,1]==1]),
                                       rx2=summary(metrics[use[:,1]==2]))
                    if field and case=="clean":
                        report["max_offset_error"] = np.max([d for _,d in results],0).tolist()
                    print(group,case,np.round(cases[case]["all"]["score"],5),flush=True)
                report["groups"][group] = cases
                # New masks on the same fixed windows. Treat a repetition as
                # one observation of sensitivity, never as new receivers.
                values = []
                for repeat in range(1,repeats+1):
                    jobs = [(use[i:i+128],field,"missing",seed+100000*repeat+i)
                            for i in range(0,len(use),128)]
                    runs = pool.map(audit,jobs,chunksize=1)
                    values.append(np.concatenate([x for x,_ in runs]).mean(0))
                a = np.array(values)
                diff = a[:,2,0]-a[:,0,0]
                record = dict(count=repeats,mean_score=a[:,:,0].mean(0).tolist(),
                              mean_mae=a[:,:,1].mean(0).tolist(),
                              delta_min=diff.min(),delta_max=diff.max(),
                              improved=int((diff>1.e-9).sum()),declined=int((diff< -1.e-9).sum()))
                report["missing_repeats"][group] = record
                print(group,record,flush=True)
    write_json(out,report)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache","candidate","out"):
        ap.add_argument("--"+arg,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--seed",type=int,default=249000000)
    ap.add_argument("--repeats",type=int,default=20)
    stress(**vars(ap.parse_args()))
