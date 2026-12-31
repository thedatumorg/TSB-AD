# -*- coding: utf-8 -*-
# Copyright 2026 Dmitry Parfenovich
# SPDX-License-Identifier: Apache-2.0
"""
BMPI-AD: anomaly detector built on the BMPI pressure operators (Behavioral Media-Pressure Index framework) for univariate time-series anomaly detection.
Author: Dmitry Parfenovich (ORCID 0009-0008-4222-624X), Polish-Japanese Academy of Information Technology (PJATK).
Frozen configuration (internal version v7r) evaluated in TSB-AD-U lockbox (protocol #6, model hash 8ff24cf5...).
Pipeline: BMPI channels (base, KMeans shape, kNN to clean prefix / whole series, silence, point)
-> BMPI-C/N global normalisation -> Adaptive Tail Protection -> v6 fusion and fast/slow lines
-> BMPI Signal Rescue (conditional exceedance of single channels/scales) -> S = F_main + 0.25 R'.
Semi-supervised: uses the anomaly-free training prefix as reference.
"""
import numpy as np, pandas as pd
from scipy.stats import norm
from numpy.lib.stride_tricks import sliding_window_view as swv

sig=lambda v: 1/(1+np.exp(-v))

CH=["pt","dif","sea","den","vol"]

V2_W=(0,0.5,1,1,1)

def _rsb(x,window):
    c=np.concatenate([[0.0],np.cumsum(np.nan_to_num(x))]); t=np.arange(len(x)); lo=np.maximum(0,t-window); return c[t]-c[lo]

def causal_z(x,window,min_obs):
    s=pd.Series(np.asarray(x,float)); mu=s.rolling(window,min_periods=min_obs).mean().shift(1); sd=s.rolling(window,min_periods=min_obs).std().shift(1)
    return ((s-mu)/sd).clip(-4,4).fillna(0.0).values

def robust_zc(x,W):
    s=pd.Series(x); m=min(30,W); med=s.rolling(W,min_periods=m).median().shift(1)
    mad=(s-med).abs().rolling(W,min_periods=m).median().shift(1)*1.4826
    return ((s-med)/mad.replace(0,np.nan)).fillna(0).to_numpy()

def rz_abs(v,W): return np.abs(robust_zc(v,W)).clip(0,4)

def channels(x,per,W):
    P=max(per,1); zr=robust_zc(x,W); ch={}
    ch["pt"]=np.abs(zr).clip(0,4); ch["dif"]=rz_abs(np.r_[0,np.diff(x)],W)
    xs=np.r_[np.zeros(P),x[P:]-x[:-P]] if len(x)>P else np.zeros(len(x))
    ch["sea"]=rz_abs(xs,W); ch["sea"][:P]=0
    n=len(x); nb=int(np.ceil(n/P)); pad=nb*P-n
    fl=np.r_[(np.abs(zr)>3).astype(float),np.zeros(pad)].reshape(nb,P); N=np.r_[np.ones(n),np.zeros(pad)].reshape(nb,P).sum(1); K=fl.sum(1)
    pi0=2*(1-norm.cdf(3)); win=max(int(20*per/P),50); zmin=max(win//2,10)
    p0=(_rsb(K,win)+200*pi0)/(_rsb(N,win)+200)
    zd=np.where(N>0,(K-N*p0)/np.sqrt(np.maximum(N*p0*(1-p0),1e-12)),0).clip(-4,4)
    xb=np.r_[x,np.full(pad,np.nan)].reshape(nb,P)
    act=np.log1p(np.nanmedian(np.abs(xb-np.nanmedian(xb,1,keepdims=True)),1)) if P>1 else np.zeros(nb)
    zv=np.maximum(0,causal_z(act,win,zmin))
    ch["den"]=np.repeat(np.maximum(0,zd),P)[:n]; ch["vol"]=np.repeat(zv,P)[:n]
    return ch

def win_matrix(x,P,maxdim=64,maxwin=150000):
    n=len(x); L=max(P,4)
    if n<=L+1: return None,None,None
    stride=max(1,int(np.ceil((n-L+1)/maxwin))); starts=np.arange(0,n-L+1,stride)
    step=max(1,int(np.ceil(L/maxdim))); cols=np.arange(0,L,step)
    return x[starts[:,None]+cols[None,:]],starts,L

def spread(vals,starts,L,n):
    acc=np.zeros(n+1); cnt=np.zeros(n+1)
    np.add.at(acc,starts,vals); np.add.at(acc,np.minimum(starts+L,n),-vals)
    np.add.at(cnt,starts,1); np.add.at(cnt,np.minimum(starts+L,n),-1)
    a=np.cumsum(acc)[:n]; c=np.cumsum(cnt)[:n]; return np.where(c>0,a/np.maximum(c,1),0)

def shape_channels(x,per,seed=0,k_clusters=20):
    from sklearn.cluster import MiniBatchKMeans
    n=len(x); P=max(per,4); Wm,starts,L=win_matrix(x,P)
    if Wm is None: return {"pca":np.zeros(n),"km":np.zeros(n),"pcaL":np.zeros(n)}
    out={}
    for tag,M in [("pca",Wm-Wm.mean(1,keepdims=True)),("pcaL",Wm)]:
        mu=M.mean(0); sd=M.std(0)+1e-12; Z=(M-mu)/sd
        rng=np.random.default_rng(seed); samp=Z[rng.choice(len(Z),min(len(Z),20000),replace=False)]
        _,s,Vt=np.linalg.svd(samp,full_matrices=False); k=int(np.searchsorted(np.cumsum(s**2)/np.sum(s**2),0.9)+1); V=Vt[:k]
        out[tag]=spread(((Z-(Z@V.T)@V)**2).sum(1),starts,L,n)
        if tag=="pca":
            km=MiniBatchKMeans(n_clusters=min(k_clusters,len(Z)),random_state=seed,n_init=3,batch_size=4096).fit(samp)
            out["km"]=spread(km.transform(Z).min(1),starts,L,n)
    return out

def win_feats(x,w,starts):
    Wn=swv(x,w)[starts]                       # (m,w)
    d=np.diff(Wn,axis=1)
    st=np.stack([Wn.std(1),Wn.max(1)-Wn.min(1),Wn.max(1),Wn.min(1),Wn.mean(1),d.std(1),np.abs(d).mean(1),np.abs(d).max(1)],1)
    L=min(32,w); idx=np.linspace(0,w,L+1).astype(int)
    z=(Wn-Wn.mean(1,keepdims=True))/(Wn.std(1,keepdims=True)+1e-8)
    sh=np.add.reduceat(z,idx[:-1],axis=1)/np.diff(idx)
    return st,sh

def knn(Q,R,k,qs=None,rs=None,excl=0,chunk=2000):
    out=np.empty(len(Q)); r2=(R**2).sum(1)
    for a in range(0,len(Q),chunk):
        q=Q[a:a+chunk]; D=np.maximum((q**2).sum(1)[:,None]+r2[None,:]-2*q@R.T,0)
        if excl: D[np.abs(qs[a:a+chunk,None]-rs[None,:])<excl]=np.inf
        kk=min(k,D.shape[1])-1; out[a:a+chunk]=np.sqrt(np.partition(D,kk,axis=1)[:,kk])
    out[~np.isfinite(out)]=np.nanmax(out[np.isfinite(out)]) if np.isfinite(out).any() else 0
    return out

def robz(d):
    med=np.median(d); mad=1.4826*np.median(np.abs(d-med)); return np.clip((d-med)/max(mad,0.1*d.std()+1e-9,1e-9),0,None)

def ref_raw(x,per,ntr,maxq=10000,nref=2000,seed=0):
    n=len(x); xs=(x-x.mean())/(x.std()+1e-12); rng=np.random.default_rng(seed)
    P=max(per,4); scales=sorted({s for s in [16,64,256,P,2*P] if 4<=s<=max(8,n//4)})
    T={};S={}
    for j,w in enumerate(scales):
        nw=n-w+1; stride=max(1,int(np.ceil(nw/maxq))); qs=np.arange(0,nw,stride)
        st,sh=win_feats(xs,w,qs); stz=(st-st.mean(0))/(st.std(0)+1e-8)
        cT=np.zeros(len(qs)); cS=np.zeros(len(qs)); tmask=qs+w<=ntr; hasT=tmask.sum()>=5
        for F in (stz,sh):
            if hasT:
                ti=np.where(tmask)[0]; ti=rng.choice(ti,min(len(ti),nref),replace=False); cT+=robz(knn(F,F[ti],1))
            si=rng.choice(len(qs),min(len(qs),nref),replace=False); cS+=robz(knn(F,F[si],3,qs,qs[si],excl=w))
        S[j]=spread(cS,qs,w,n); T[j]=spread(cT,qs,w,n) if hasT else np.zeros(n)
    return T,S,len(scales)

def point_raw(x):
    x=(x-np.median(x))/(np.std(x)+1e-12); xp=np.r_[x[0],x,x[-1]]
    lin=np.abs(xp[1:-1]-(xp[:-2]+xp[2:])/2); spike=np.minimum(np.abs(xp[1:-1]-xp[:-2]),np.abs(xp[2:]-xp[1:-1]))
    ham=np.abs(x-pd.Series(x).rolling(7,center=True,min_periods=1).median().values); return lin,spike,ham

def silence_raw(x,per):
    P=max(per,4); s=pd.Series((x-x.mean())/(x.std()+1e-12))
    lsd=np.log(s.rolling(P,center=True,min_periods=2).std().fillna(0).values+1e-6)
    flat=pd.Series((np.r_[1,np.diff(x)]==0).astype(float)).rolling(P,center=True,min_periods=1).mean().values
    return lsd,flat

def parts_compute(x,per,ntr):
    ch=channels(x,per,int(np.clip(10*per,50,2000))); base=sum(wi*ch[c] for wi,c in zip(V2_W,CH) if wi)/sum(V2_W)
    sh=shape_channels(x,per); T,S,ns=ref_raw(x,per,ntr); lin,spike,ham=point_raw(x); lsd,flat=silence_raw(x,per)
    d=dict(base=base,km=sh['km'],lin=lin,spike=spike,ham=ham,lsd=lsd,flat=flat)
    for j in range(ns): d[f'T{j}']=T[j]; d[f'S{j}']=S[j]
    d={k:np.asarray(v,np.float32) for k,v in d.items()}; d['ns']=np.array([ns]); return d

UQ=(np.arange(24)+0.5)/24

TGT=0.2423

TAU=1.5

def solve_s(dq):
    lo=np.full(len(dq),1e-12); hi=np.maximum(dq.max(1),1e-12)*20
    for _ in range(40):
        mid=np.sqrt(lo*hi); f=sig(2*(dq/mid[:,None]-1.5)).mean(1)-TGT
        hi=np.where(f<0,mid,hi); lo=np.where(f<0,lo,mid)
    return np.sqrt(lo*hi)

def solve_c(q,s):
    lo=q.min(1)-1e-9; hi=q.max(1)+1e-9
    for _ in range(40):
        mid=(lo+hi)/2; u=(q-mid[:,None])/s[:,None]; g=(sig(2*(u-TAU))-sig(2*(-u-TAU))).sum(1)
        lo=np.where(g>0,mid,lo); hi=np.where(g>0,hi,mid)
    return (lo+hi)/2

def bmpi_cn(Wm):
    q=np.quantile(Wm,UQ,axis=1).T; c=(Wm.min(1)+Wm.max(1))/2
    for _ in range(3):
        dq=np.quantile(np.abs(Wm-c[:,None]),UQ,axis=1).T; s=solve_s(dq); c=solve_c(q,s)
    return c,s

def bmpi_z_global(v):
    v=np.asarray(v,float); sub=v[::max(1,len(v)//200000)]; c,s=bmpi_cn(sub[None,:]); return (v-c[0])/max(s[0],1e-12)

GZ=lambda v,sign=1: bmpi_z_global(np.asarray(v,float)*sign)

roll=lambda v,L: pd.Series(v).rolling(max(int(L),1),center=True,min_periods=1).mean().values

def lines(lin,per): fast=sig(lin-1); return np.maximum(fast,roll(fast,max(per,1)))

def capm(z,mode,ref,q=0.999,alpha=1.0):
    z=np.clip(z,0,None)
    if mode=='hard': return np.minimum(z,4)
    if mode=='soft4': return np.where(z>4,4+np.log1p(z-4),z)
    tau=max(4.0,float(np.quantile(z[ref],q)))                       # Adaptive Tail Protection
    return np.minimum(z,4)+alpha*np.log1p(np.clip(z-tau,0,None)/alpha)

def fusionm(Z,per,mode,ref,q=0.999):
    f=lambda z: capm(z,mode,ref,q)
    c={k:f(Z[k]) for k in ('km','kT','kS','pt','sil')}; c['base']=np.clip(Z['base'],0,4)
    Ts=[f(z) for z in Z['Tsc']]; Ss=[f(z) for z in Z['Ssc']]
    gT=1/(1+2*np.std(Ts,0)/(np.mean(Ts,0)+0.5)) if len(Ts)>1 else 1; gS=1/(1+2*np.std(Ss,0)/(np.mean(Ss,0)+0.5)) if len(Ss)>1 else 1
    num=0.5*c['base']+0.5*c['km']+2*gT*c['kT']+2*gS*c['kS']+0.25*c['sil']; den=0.5+0.5+2*gT+2*gS+0.25
    return num/den+0.1*np.mean([c['base']>2,c['km']>2,c['kT']>2,c['kS']>2,c['pt']>2],0)

def cond_resid(A,F,ref,nb=5):
    """[ (A - Q95(A|F)) / s ]_+ with Q95 per F-quantile bin estimated on ref (clean prefix)"""
    Fr,Ar=F[ref],A[ref]; edges=np.unique(np.quantile(Fr,np.linspace(0,1,nb+1)))
    if len(edges)<3: q=np.quantile(Ar,0.95); s=max(np.std(Ar),0.1); return np.clip((A-q)/s,0,None)
    bi=np.clip(np.searchsorted(edges,Fr,side='right')-1,0,len(edges)-2); qb=np.array([np.quantile(Ar[bi==b],0.95) if (bi==b).sum()>=5 else np.quantile(Ar,0.95) for b in range(len(edges)-1)])
    centers=(edges[:-1]+edges[1:])/2; q=np.interp(F,centers,qb); s=max(1.4826*np.median(np.abs(Ar-np.median(Ar))),0.1)
    return np.clip((A-q)/s,0,None)

def rescue_g(Zset,F,ref,thr,per,fallback):
    Rj=np.max([cond_resid(np.clip(z,0,None),F,ref) for z in Zset],0)       # joint max over protection channels
    t=float(np.quantile(Rj[ref],thr))
    if fallback and ref.sum()<max(1000,20*max(per,1)): t=max(t,float(np.quantile(Rj,thr)))   # conservative mode for short reference
    Rc=np.clip(Rj-t,0,None); return Rc/(1+Rc)

def lockbox_scores(x,y_unused,per,ntr):
    p=parts_compute(x,per,ntr); ns=int(p['ns'][0]); n=len(x)
    Tsc=[GZ(p[f'T{j}']) for j in range(ns)]; Ssc=[GZ(p[f'S{j}']) for j in range(ns)]
    Z=dict(base=p['base'].astype(float),km=GZ(p['km']),kT=GZ(np.mean([p[f'T{j}'] for j in range(ns)],0)),kS=GZ(np.mean([p[f'S{j}'] for j in range(ns)],0)),
           sil=np.maximum(GZ(p['lsd'],-1),GZ(p['flat'])),spike=GZ(p['spike']),ham=GZ(p['ham']),lin_pt=GZ(p['lin']),Tsc=Tsc,Ssc=Ssc)
    Z['pt']=np.max([Z['spike'],Z['ham'],Z['lin_pt']],0)
    ref=np.arange(n)<ntr if ntr>=200 else np.ones(n,bool)
    ALL=[Z[k] for k in ('km','kT','kS','spike','ham','lin_pt','base')]+Tsc+Ssc
    LH=fusionm(Z,per,'hard',ref); LA=fusionm(Z,per,'at',ref,0.999)
    v6=lines(LH,per)
    A=lines(LA,per)+0.25*rescue_g(ALL,LA,ref,0.995,per,False)
    B=v6+0.25*rescue_g(ALL,LH,ref,0.995,per,False)
    return dict(ctrl_v6=v6,A=A,B=B)

def bmpi_v7r_score(x, n_train, period=None):
    """Return BMPI-v7r anomaly score (1-D, len(x)) for a univariate series x with clean prefix length n_train."""
    x = np.asarray(x, float).ravel()
    if period is None:
        from ..utils.slidingWindows import find_length_rank
        period = find_length_rank(x, rank=1)
    return lockbox_scores(x, None, int(period), int(n_train))['A']


try:
    from .base import BaseDetector
except Exception:          # standalone use
    BaseDetector = object

class BMPI_AD(BaseDetector):
    """TSB-AD wrapper. fit(X_train) stores the clean prefix; decision_function(X) scores the full series X,
    whose first len(X_train) points are the training prefix (as in TSB-AD Run_Detector_U)."""
    def __init__(self, period=None):
        try: super().__init__()
        except Exception: pass
        self.period = period
    def fit(self, X, y=None):
        self.n_train_ = int(np.asarray(X).shape[0]); return self
    def decision_function(self, X):
        x = np.asarray(X, float)[:, 0] if np.asarray(X).ndim == 2 else np.asarray(X, float)
        s = bmpi_v7r_score(x, self.n_train_, self.period)
        self.decision_scores_ = s
        return s

def _run_BMPI_AD_univariate(data_train, data_test, period=None):
    clf = BMPI_AD(period=period); clf.fit(data_train)
    return clf.decision_function(data_test).ravel()


# ---------------------------------------------------------------- multivariate (BMPI-AD-M v1)
# The frozen univariate BMPI-AD is run on the continuous channels and the channel scores are merged at every step:
#   a channel takes part if it is not constant; it is continuous if it takes more than 2 distinct values over the series
#   (channels with at most 2 values are switches and are left out); merge = mean of the scores with 1-3 continuous
#   channels, mean of the 3 highest scores at each step with more; with no continuous channel, mean over all channels.
# On a univariate series this is exactly the univariate score (the TSB-AD-U submission is unchanged).
KCAT, TOPK = 2, 3


def _run_BMPI_AD_multivariate(data_train, data_test, period=None):
    X = np.asarray(data_test, float); tr = len(data_train)
    def one(j):
        s = np.asarray(_run_BMPI_AD_univariate(X[:tr, j:j + 1], X[:, j:j + 1], period), float).ravel()
        return np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    nz = [j for j in range(X.shape[1]) if np.nanstd(X[:, j]) > 0]
    if not nz:
        return np.zeros(len(X))
    cont = [j for j in nz if len(np.unique(X[:, j])) > KCAT]
    if not cont:
        return np.vstack([one(j) for j in nz]).mean(0)
    S = np.vstack([one(j) for j in cont])
    return S.mean(0) if len(cont) <= TOPK else np.sort(S, 0)[-TOPK:].mean(0)


def run_BMPI_AD_Semisupervised(data_train, data_test, period=None):
    X = np.asarray(data_test)
    if X.ndim == 2 and X.shape[1] > 1:
        return _run_BMPI_AD_multivariate(data_train, data_test, period)
    return _run_BMPI_AD_univariate(data_train, data_test, period)
