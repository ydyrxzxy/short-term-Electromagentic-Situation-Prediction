"""Device/date holdouts and matched channel replays for RC3.3."""
import argparse
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from ctp3.engines.receiver import forecast
from ctp3.engines.resolution import guarded,resolve,weights
from ctp3.engines.short_window import duty_forecast,field_forecast
from prepare_ambiguity import RC32
from prepare_receiver import references,setup
from train_calibration import rows as radio_rows
from train_receiver import data,fit,fold,select,predict,performance,summarize
from train_resolution import fit_networks,fit_field
from train_selectors import read_json,write_json,sha256_file,load_config

COLUMNS = ["untrained","v1","rc31","rc32","rc33"]


def profile(candidate):
    cfg = load_config(candidate)
    if (not cfg.get("resolution.loaded") or
            cfg.get("transfer.sha256")!=read_json(RC32)["transfer"]["sha256"]):
        raise ValueError("missing resolution or changed RC3.2 weights")
    return cfg


def published(cfg,h,b,field):
    task = "field" if field else "occupancy"
    params = cfg.get(task+".receiver_model")
    model = cfg.get(task+".resolution_model")
    def previous(x,ref):
        raw = (ref[:5],1.,"robust_drift" if ref[-1] else "ordinary")
        return forecast(x,np.arange(-9,1),raw,raw,params,field)[0]
    old = np.stack([previous(x,ref) for x,ref in zip(h,b)])
    return old,model


def independent(cache,source,h,b,field):
    # Select the previous estimator on two opposite-date folds of this
    # source device. Never use the other receiver to tune either stage.
    stats = [fold((cache,field,d,source,False)) for d in (27,28)]
    _,params,_ = select(stats,field)
    t,r = data(cache,[27,28],field)
    keep = t[:,1]==source
    t,r = t[keep],r[keep]
    forest = fit(t[r[:,-1]==0],field)
    rows = np.zeros((len(h),22))
    rows[:,7:17] = h
    candidates,gains = predict(forest,rows,field)
    raw = b[:,:5]
    old = raw+params["weight"]*np.clip(candidates[:,params["choice"]]-raw,
                                      -params["limit"],params["limit"])
    veto = b[:,-1]>0
    if not field:
        veto |= gains[:,5:].max(1)<.005
    old[veto] = raw[veto]
    if field:
        model,meta = fit_field(t,r)
    else:
        saved,meta = fit_networks(t,r,1)
        model = weights(saved)
    return old,model,dict(previous=params,correction=meta)


def evaluate(h,y,b,old,model,field):
    new,used = resolve(h,b[:,:5],old,b[:,-1]>0,model,field)
    paths = np.stack([b[:,:5],b[:,5:10],b[:,10:15],old,new],axis=1)
    if not np.isfinite(paths).all():
        raise ValueError("invalid forecast")
    return performance(paths,y[:,None,:],field),used


def summary(scores,used):
    record = summarize(scores)
    v1 = scores[:,1,0]
    final = scores[:,-1,0]
    record.update(used=int(used.sum()),wins_v1=int((final>v1+1.e-8).sum()),
                  losses_v1=int((final<v1-1.e-8).sum()))
    return record


def incomplete(cache,source,field,r):
    """Retrain on one device and mask only histories in the other device."""
    rows,b = data(cache,[27,28],field)
    keep = rows[:,1]==source
    model,meta = fit_networks(rows[keep],b[keep],1,masked=True,field=field)
    nets = weights(model,42 if field else 45,4 if field else 8)
    rng = np.random.default_rng(280000000+source)
    result = {"training":meta,"mask_seed":280000000+source}
    variations = defaultdict(list)
    for scenario in ["stale"]+["missing"]*10:
        forecasts = []
        failures = []
        for h in r[:,7:17]:
            valid = np.ones(10,bool)
            if scenario=="stale":
                valid[-1] = False
            else:
                valid[rng.choice(9,2,replace=False)] = False
            # With fewer than ten minutes, both frozen references use the
            # short-window forecast. No dual-device selector is invoked.
            t = np.arange(-9,1)[valid]
            y = h[valid]
            raw = field_forecast(y) if field else duty_forecast(y,times=t)
            new = guarded(y,t,raw,raw,None,field,"audit",[],failures,masked=nets)
            forecasts.append([raw[0],new[0]])
        if failures:
            raise ValueError("failed masked transfer")
        scores = performance(np.asarray(forecasts),r[:,None,17:],field)
        for band in range(1 if field else 2):
            key = scenario+("_band" if band else "_channel")
            batch = scores[r[:,3]==band]
            # Preserve the first draw and summarize sensitivity separately.
            if key not in result:
                result[key] = summarize(batch)
            if scenario=="missing":
                variations[key].append(batch.mean(0))
    result["sensitivity"] = {}
    for name,draws in variations.items():
        a = np.stack(draws)
        delta = a[:,1,0]-a[:,0,0]
        result["sensitivity"][name] = dict(count=len(a),score=a[:,:,0].mean(0).tolist(),
            mae=a[:,:,1].mean(0).tolist(),delta_min=delta.min(),delta_max=delta.max(),
            improved=int((delta>1.e-9).sum()),declined=int((delta< -1.e-9).sum()))
    return result


def audit(args):
    cache,candidate,field,source = args
    task = "field" if field else "occupancy"
    r,b = data(cache,[29],field)
    meta = {}
    if source:
        keep = r[:,1]!=source
        r,b = r[keep],b[keep]
        old,model,meta = independent(cache,source,r[:,7:17],b,field)
    else:
        old,model = published(profile(candidate),r[:,7:17],b,field)
    scores,used = evaluate(r[:,7:17],r[:,17:],b,old,model,field)
    groups = {}
    for rx in sorted(set(r[:,1].astype(int))):
        for band in range(1 if field else 2):
            mask = (r[:,1]==rx)&(r[:,3]==band)
            name = f"rx{rx}_"+("band" if band else "channel")
            disjoint = mask&(r[:,6]%15==0)
            result = summary(scores[disjoint],used[disjoint])
            print(task,source,name,"disjoint",np.round(result["score"],6),
                  np.round(result["mae"],5),flush=True)
            groups[name] = dict(all=summary(scores[mask],used[mask]),disjoint=result)
    record = dict(training_receiver=source or "both",groups=groups,fit=meta)
    if source:
        record["incomplete"] = incomplete(cache,source,field,r[r[:,6]%15==0])
    return task+"_"+str(source),record


def replay(candidate,radio,bands):
    setup()
    cfg = profile(candidate)
    grouped = defaultdict(list)
    for key,source,task,seq in radio_rows(radio,bands):
        if key[:2]=="29":
            grouped[task,source].append((key,seq))
    result = {}
    for (task,source),records in grouped.items():
        field = task=="field"
        keys = np.array([k for k,_ in records])
        rows = np.stack([v for _,v in records])
        b = np.stack([references(np.r_[0,0,int(not field),0,0,0,0,v]) for v in rows])
        h = rows[:,:10]
        old,model = published(cfg,h,b,field)
        scores,used = evaluate(h,rows[:,10:],b,old,model,field)
        report = summary(scores,used)
        report["trials"] = {k:summary(scores[keys==k],used[keys==k]) for k in sorted(set(keys))}
        print(task,source,"paired",np.round(report["score"],6),np.round(report["mae"],5),flush=True)
        result[task+"_"+source] = report
    return result


def verify(cache,candidate,radio,bands,out,workers):
    if out.exists():
        raise FileExistsError(out)
    profile(candidate)
    jobs = [(cache,candidate,f,s) for f in (True,False) for s in (0,1,2)]
    with Pool(workers) as pool:
        pending = pool.map_async(audit,jobs)
        paired = replay(candidate,radio,bands)
        held = dict(pending.get())
    write_json(out,dict(columns=COLUMNS,incomplete_columns=["v1","rc33"],checks=held,paired=paired,test_day=29,
        candidate=sha256_file(candidate),reference=sha256_file(RC32),
        channel_sha256=sha256_file(radio),band_sha256=sha256_file(bands),
        cache_sha256=sha256_file(cache/"manifest.json")))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache","candidate","radio","bands","out"):
        ap.add_argument("--"+arg,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=6)
    verify(**vars(ap.parse_args()))
