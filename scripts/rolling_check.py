"""Five-minute hindcasts from varying history lengths. Windows overlap."""
import argparse
from pathlib import Path
import numpy as np
from datetime import timedelta, timezone
from replay_trials import samples, metrics, ROOT, STARTS, TRIALS, write_json, write_csv, track_errors
from ctp3.engines.short_window import field_forecast, duty_forecast
from ctp3.config import load_config
from ctp3.engines.track import TrackEngine
from ctp3.schema import CanonicalDataset, TrackRecord


def evaluate(data, minute, offset=0):
    levels, duty, tracks = data
    rows = []
    for key, y in levels.items():
        if not np.isfinite(y[:minute]).all():
            continue
        path = field_forecast(y[:minute])[0]
        for i, actual in enumerate(y[minute:minute+5]):
            if np.isfinite(actual):
                rows.append([key[0],"field",str(key[1:]),i,abs(path[i]-actual)])
    for (key,src), pairs in duty.items():
        y = np.divide(pairs[:,0], pairs[:,1], out=np.full(15,np.nan), where=pairs[:,1]>0)
        ix = np.flatnonzero(np.isfinite(y[:minute]))
        if len(ix) and np.isfinite(y[minute:minute+5]).all():
            pred = duty_forecast(y[ix], times=ix+1-minute)[0].mean()
            rows.append([key,"occupancy",src,0,abs(y[minute:minute+5].mean()-pred)])
    config = load_config(ROOT / "configs" / "official_pipeline.json")
    for key in TRIALS:
        targets = {}
        cutoff = minute * 60 + offset
        start = STARTS[key].replace(tzinfo=timezone(timedelta(hours=8)))
        origin = start + timedelta(seconds=cutoff)
        history = CanonicalDataset(origin_utc=origin)
        for (trial,src), seq in tracks.items():
            if trial != key:
                continue
            a = np.array(seq)
            hist = a[a[:,0]<cutoff]
            history.tracks.extend(TrackRecord(src, start + timedelta(seconds=float(sec)), x, y,
                                              source_id=src) for sec, x, y in hist)
            targets[src] = a[(a[:,0]>=cutoff)&(a[:,0]<cutoff+300)]
        result = TrackEngine(history, config).predict(origin)
        predictions = {track["trajectory_id"]: track for track in result["tracks"]}
        for src,y in targets.items():
            if not len(y):
                continue
            dist = track_errors(predictions.get(src), origin, y, cutoff)
            rows.extend([key,"track",src,int(sec-cutoff),d] for sec,d in zip(y[:,0],dist))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data/trials_final")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    data = samples(args.data)
    report = {}
    for minute in range(6,11):
        rows = evaluate(data,minute)
        report[minute] = {task: metrics(rows,task,4) for task in ("field","occupancy","track")}
        write_csv(args.output/f"{minute}.csv",["trial","task","id","offset","error"],rows)
        print(minute,[(k,v["mae_observed"],v["score_fraction"]) for k,v in report[minute].items()])
        if minute < 10:
            shifted = evaluate(data,minute,30)
            report[f"{minute}.5"] = {"track":metrics(shifted,"track",4)}
    write_json(args.output/"summary.json",report)
