"""Evaluate nuisance augmentation without using the August 29 replay."""
from argparse import ArgumentParser
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ctp3.engines.short_window import duty_forecast,field_forecast
from ctp3.engines.utility import guarded
from iq_fluctuations import dates
from stress_resolution import CASES,perturb
from train_receiver import performance,summarize
from train_selectors import sha256_file,write_json
from train_utility import fit,load_noise,policy,read_rows,save_model


def predict(history,field,models):
    paths = []
    warnings,failures = [],[]
    for row in history:
        keep = np.isfinite(row)
        y,t = row[keep],np.arange(-9,1)[keep]
        base = field_forecast(y) if field else duty_forecast(y,times=t)
        paths.append([guarded(y,t,base,base,m,field,"test",warnings,failures)[0] for m in models])
    if failures:
        raise ValueError(warnings[:1])
    return np.array(paths)


def compare(job):
    cache,aux,day,field,source_days,workers = job
    noise,counts = load_noise(aux,day,source_days)
    train = read_rows(cache,[day],field)
    test = read_rows(cache,[55-day],field)
    test = test[(test[:,6]%15==0)&(np.isfinite(test[:,7:17]).sum(1)>=2)]
    models = []
    for extra in (None,noise):
        forest,info = fit(train,field,workers,extra)
        models.append(save_model(forest,policy(field),test[:80,7:17],field))
    rng = np.random.default_rng(351000000+day)
    groups = {}
    for rx in (1,2):
        for band in range(1 if field else 2):
            choices = test[(test[:,1]==rx)&(test[:,3]==band)]
            # Use the same held-out rows in both treatments, equally weighting
            # receiver types irrespective of how many frequencies they detect.
            group = {}
            for complete in (True,False):
                use = choices[np.isfinite(choices[:,7:17]).all(1)==complete]
                use = use[rng.choice(len(use),size=min(420,len(use)),replace=False)]
                for case in (CASES if complete else ("partial",)):
                    h = use[:,7:17]
                    if complete:
                        h = perturb(h,field,case,rng.integers(2**32))
                    paths = predict(h,field,models)
                    a = performance(paths,use[:,None,17:],field)
                    group[case] = summarize(a)
            groups[f"rx{rx}_band{band}"] = group
    print(day,field,info,flush=True)
    return ("field" if field else "occupancy"),day,dict(groups=groups,iq_train=counts["iq_train"],
                                                         sweeps=counts["sweep_pairs"])


def validate(index,aux,cache,out,workers):
    import h5py
    if out.exists():
        raise FileExistsError(out)
    with h5py.File(index,"r") as f, np.load(aux/"iq.npz",allow_pickle=False) as z:
        source_days = dates(f["sources/path"].asstr()[:])
        np.testing.assert_array_equal(z["owner"],f["windows/source_id"][:])
        np.testing.assert_array_equal(z["crc"],f["windows/crc32_float32_le"][:])
        np.testing.assert_array_equal(z["train"],f["sources/split"].asstr()[:]=="train")
    tasks = {"field":{},"occupancy":{}}
    jobs = [(cache,aux,day,field,source_days,workers) for day in (27,28) for field in (True,False)]
    with Pool(4) as pool:
        for name,day,report in pool.imap_unordered(compare,jobs):
            tasks[name][str(day)] = report
    metrics = {}
    for name,results in tasks.items():
        # Equal weight for actual histories (full and partial). Together, all
        # four artificial stress tests have the weight of one real stratum.
        rows = []
        for r in results.values():
            for g in r["groups"].values():
                scores = np.array([g[k]["score"] for k in ("clean","partial",*CASES[1:])])
                rows.append(np.vstack([scores[:2],scores[2:].mean(0)]).mean(0))
        control,mixed = np.mean(rows,0)
        metrics[name] = dict(control=control,mixed=mixed,add_noise=bool(mixed>control))
    print(metrics,flush=True)
    write_json(out,dict(columns=["control","mixed"],split="opposite_day",
                        cache=sha256_file(cache/"manifest.json"),metrics=metrics,folds=tasks))


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    for name in ("index","aux","cache","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=1,help="threads per fold")
    validate(**vars(ap.parse_args()))
