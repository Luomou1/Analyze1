"""逐像素干扰量Schur消元后的可辨识公共运动；不改变扫描原点/尺度。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import LgError

from .model import calibrate,refine_heights


@dataclass(frozen=True,slots=True)
class MotionFit:
    positions: np.ndarray
    coefficients: np.ndarray
    heights: np.ndarray
    losses: tuple
    rank: int


def motion_system(y,z,fit,kernel,q,weights):
    normal=np.zeros((len(z),len(z)));rhs=np.zeros(len(z));wave=kernel.waveform(q)
    for start in range(0,len(y),128):
        end=min(start+128,len(y));distance=z[None,:]-fit.heights[start:end,None]
        fringe=wave(distance);derivative=fit.amplitude[start:end,None]*wave(distance,1)
        # 消去每个像素的直流、幅值、高度；这些方向不能被解释成公共运动。
        nuisance=np.stack((np.ones_like(fringe),fringe,derivative),axis=2)
        nuisance/=np.maximum(np.linalg.norm(nuisance,axis=1)[:,None,:],1e-12)
        gram=np.einsum('pti,ptj->pij',nuisance,nuisance)
        values,vectors=np.linalg.eigh(gram)
        inverse=np.divide(1.,np.sqrt(np.maximum(values,1e-12)),out=np.zeros_like(values),
                          where=values>values[:,-1,None]*1e-10)
        orthogonal=(nuisance@vectors)*inverse[:,None,:]
        reduced=derivative[:,:,None]*orthogonal;w=weights[start:end]
        normal+=np.diag(np.sum(w[:,None]*derivative**2,axis=0))
        normal-=np.einsum('pti,pui,p->tu',reduced,reduced,w,optimize=True)
        residual=y[start:end]-fit.prediction[start:end]
        residual-=np.einsum('pti,pi->pt',orthogonal,np.einsum('pti,pt->pi',orthogonal,residual))
        rhs+=np.sum(w[:,None]*derivative*residual,axis=0)
    return (normal+normal.T)/2,rhs


def fit_motion(y,seed,initial,kernel,active,iterations=5):
    if (y.ndim!=2 or y.shape!=(len(initial),len(seed)) or len(active)!=len(seed)
            or not np.isfinite(y).all() or not np.isfinite(initial).all()
            or not np.isfinite(seed).all() or len(y)<8):
        raise LgError('运动输入无效')
    selected=np.flatnonzero(active)
    if len(selected)<4:raise LgError('可靠帧不足')
    gauge=np.column_stack((np.ones(len(selected)),seed[selected]))
    vectors,_=np.linalg.qr(gauge)
    projector=np.zeros((len(seed),len(seed)))
    projector[np.ix_(selected,selected)]=np.eye(len(selected))-vectors@vectors.T
    q,h,_=calibrate(y,seed,initial,kernel)
    z=seed.copy();fit=refine_heights(y,z,h,kernel,q)
    weights=np.minimum(1.,np.median(fit.rmse)/np.maximum(fit.rmse,1e-9))**2
    loss=lambda candidate:float(np.mean(weights*candidate.rmse**2))
    losses=[loss(fit)];rank=0
    for _ in range(iterations):
        normal,rhs=motion_system(y,z,fit,kernel,q,weights)
        reduced=projector@normal@projector
        values,vectors=np.linalg.eigh((reduced+reduced.T)/2)
        good=values>max(values[-1]*1e-6,1e-9);rank=int(good.sum())
        if not rank:break
        modes=vectors[:,good]
        delta=projector@(modes@((modes.T@(projector@rhs))/(values[good]+.005*values[-1])))
        accepted=False
        for alpha in (1.,.5,.25,.125):
            proposed=z+alpha*delta
            if np.max(abs(proposed-seed))>.012:continue
            candidate=refine_heights(y,proposed,fit.heights,kernel,q,iterations=4)
            if loss(candidate)<losses[-1]*(1-1e-9):
                z,fit=proposed,candidate;losses.append(loss(candidate));accepted=True
                break
        if not accepted:break
    return MotionFit(z,q,fit.heights,tuple(losses),rank)
