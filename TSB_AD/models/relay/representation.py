"""Dimension-free level, change and counterfactual evidence for a rectangular residual matrix."""
import numpy as np

def standard(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0)
    return x / np.maximum(x.std(axis=0), 1e-12)

def reliability(raw,err):
    # Per-measurement skill of the out-of-fold predictions against an intercept.
    # Uses the entire unlabelled record for calibration, not a causal estimate.
    return np.clip(1.-np.mean(err**2,axis=0)/np.maximum(np.mean(raw**2,axis=0),1e-24),0.,1.)

def adjusted(raw,err):
    weight=reliability(raw,err)
    return raw+(err-raw)*weight,weight

def diff(x):
    return np.diff(x,axis=0,prepend=x[:1])

def moment(r):
    n,m=r.shape
    p=(r.T@r)/n
    p.flat[::m+1]+=.01
    p=np.linalg.inv(p)
    u=r@p
    j=np.sqrt(np.maximum(0,(r*u).mean(1)))
    partial=np.abs(u/np.sqrt(p.diagonal()))
    mag=np.abs(r)
    return np.column_stack((mag.mean(1),mag.max(1),np.sqrt((r*r).mean(1)),j,partial.max(1),partial.mean(1)))

def encode(raw,res,weight):
    # [0:6] level, [6:12] change, [12:16] before/after comparison, [16:18] context
    n,m=raw.shape
    z=standard(res)
    level=moment(z)
    motion=moment(standard(diff(z)))
    base=standard(raw)
    b=np.abs(base).mean(1)
    d=np.abs(standard(diff(base))).mean(1)
    return np.column_stack([level,motion,b,d,np.maximum(level[:,0]-b,0),
        np.maximum(motion[:,0]-d,0),np.broadcast_to([np.log(m),weight.mean()],(n,2))]).astype('f')

def features(raw,err):
    res,w=adjusted(raw,err)
    return encode(raw,res,w)
