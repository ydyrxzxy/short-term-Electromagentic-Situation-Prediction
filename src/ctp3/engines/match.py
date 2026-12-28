"""Competition routing with causal checks on the last observed field minutes."""
import numpy as np

from .short_window import field_forecast
from .utility import PROTECTED, guarded


def validated_level(values,times,base,model,name,warnings,failures,*,end=0):
    """Keep V1.0 unless the same method predicts two recent cutoffs better."""
    if not model or base[2] in PROTECTED or len(base[0])!=5:
        return base
    y,t = np.asarray(values,float),np.asarray(times,float)
    if y.shape!=(10,) or not np.array_equal(t,np.arange(end-9,end+1)):
        return base
    trial = guarded(y,t,base,base,model,True,name,warnings,failures,end=end)
    if trial is base:
        return base
    gain = 0.
    for k in (7,8):
        older = field_forecast(y[:k])
        other = guarded(y[:k],t[:k],older,older,model,True,name,warnings,failures,end=t[k-1])
        if other is older:
            return base
        a = abs(older[0][:10-k]-y[k:])
        b = abs(other[0][:10-k]-y[k:])
        # Require consistent improvement across both forecasts and no drop
        # in the threshold score. Avoid changes driven by rounding alone.
        if b.mean()>=a.mean() or any((b<=h).sum()<(a<=h).sum() for h in (3.,6.)):
            return base
        gain += (a-b).mean()
    if gain<.5:
        return base
    return trial[0],trial[1],"validated_"+trial[2]
