"""Small-sample, minute-resolution alternatives to the short-window predictors."""
import numpy as np

from .selection import forest_gain, selector_in_domain


def duration_duty(y):
    """Estimate remaining run length conditional on state and elapsed time."""
    ordered = np.sort(y)
    split = np.argmax(np.diff(ordered))
    gap = np.diff(ordered)[split]
    states = (y > ordered[split]).astype(int)
    edges = np.r_[0,np.flatnonzero(np.diff(states))+1,len(y)]
    # Both the first and last runs are censored by the observation interval.
    if gap < 10 or len(edges)<6 or min(np.bincount(states,minlength=2))<2:
        return None
    lengths = np.diff(edges)
    levels = [np.median(y[states==j]) for j in (0,1)]
    durations = [lengths[1:-1][states[edges[1:-2]]==j] for j in (0,1)]
    dist = {(states[-1],lengths[-1]):1.}
    result = []
    for _ in range(5):
        nxt = {}
        for (state,age), mass in dist.items():
            runs = durations[state]
            # Smooth the switching hazard with one pseudo-observation.
            hazard = (np.sum(runs==age)+.5)/(np.sum(runs>=age)+1.)
            for key, p in (((state,age+1),1-hazard),((1-state,1),hazard)):
                nxt[key] = nxt.get(key,0.)+p*mass
        result.append(sum(levels[state]*mass for (state,_),mass in nxt.items()))
        dist = nxt
    return np.array(result)


def radio_choices(task, values, baseline):
    y = np.asarray(values,float)
    d = np.diff(y)
    mid = np.median(y)
    scale = max(.5,1.4826*np.median(abs(y-mid)))
    tail = np.median(y[-3:])
    steady = np.mean(np.clip(y,mid-2*scale,mid+2*scale))
    hold = np.full(5,y[-1])
    paths = [baseline,hold,np.full(5,tail),np.full(5,steady),np.full(5,y.mean())]
    trend = np.median(d[-4:])
    drift = tail + trend*np.cumsum(.65**np.arange(5))
    if task=="field":
        # Damped drift and a level step confirmed by two observations.
        paths.extend([drift,np.full(5,np.mean(y[-2:]))])
    else:
        duration = duration_duty(y)
        paths.extend([np.clip(drift,0,100),baseline if duration is None else duration])
    features = np.array([np.log1p(scale), (tail-mid)/scale,(y[-1]-tail)/scale,
                         np.mean(np.sign(d)),np.mean(abs(d))/scale,
                         np.max(abs(d))/scale, np.mean(d>0), np.mean(d==0),
                         (np.mean(baseline)-mid)/scale, (np.mean(y)-mid)/scale,
                         (y[-5:].mean()-y[:5].mean())/scale,
                         np.log1p(np.std(y[-4:])), np.log1p(np.std(y[:6])),
                         np.mean(y)/100 if task=="occupancy" else 0.])
    return features, np.array(paths)


def predict_radio(task, values, times, original, model, warnings=None, *, target=None, failures=None):
    if len(values)!=10 or len(original[0])!=5 or np.any(np.diff(times)!=1):
        return original
    if task=="occupancy" and times[-1]!=0:
        return original
    try:
        x, paths = radio_choices(task,values,original[0])
        if not selector_in_domain(x, model):
            return original
        scores = forest_gain(x.astype(np.float32),model["trees"])
        if scores.shape != (len(paths)-1,) or not np.isfinite(scores).all():
            raise ValueError("invalid selector scores")
        if scores.max() <= model["margin"]:
            return original
    except (KeyError, ValueError, TypeError, IndexError, ArithmeticError) as exc:
        if warnings is not None:
            warnings.append(f"{task} selector disabled for {target}: {exc}")
        if failures is not None:
            failures.append(target)
        return original
    i = int(scores.argmax())+1
    # A pooled receiver model has no source identity. Do not allow a
    # correction larger than one full-credit tolerance without better labels.
    if model.get("conservative"):
        change = paths[i]-paths[0]
        discrepancy = abs(change.mean()) if task=="occupancy" else np.max(abs(change))
        if discrepancy >= 3:
            return original
    if np.allclose(paths[i], paths[0], rtol=0,atol=1.e-8):
        return original
    return paths[i], original[1], "radio_"+("base","last","tail","robust","mean","drift",
                                          "step" if task=="field" else "duration")[i]
