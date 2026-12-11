"""lg研究算法：共享连续互谱、干扰量正交运动与双空间/五折时间审核。"""
from __future__ import annotations

import numpy as np

from .errors import LgError

from .model import refine_heights
from .motion import fit_motion


def basis(z,omega):
    return np.column_stack((np.ones(len(z)),np.cos(z[:,None]*omega),np.sin(z[:,None]*omega)))


def prediction(y,z,initial,kernel,q,omega):
    design=basis(z,omega);wave=kernel.waveform(q)
    free=np.empty_like(y,dtype=float);shared=np.empty_like(y,dtype=float)
    for fold in range(5):
        test=np.arange(len(z))%5==fold;train=~test;matrix=design[train]
        if len(matrix)<=matrix.shape[1] or np.linalg.cond(matrix)>1e5:
            raise LgError('时间留出后自由谱观测不足或病态')
        coefficients=np.linalg.lstsq(matrix,y[:,train].T,rcond=None)[0]
        free[:,test]=(y[:,test]-(design[test]@coefficients).T)**2
        fit=refine_heights(y[:,train],z[train],initial,kernel,q)
        fringe=wave(z[test][None,:]-fit.heights[:,None])
        shared[:,test]=(y[:,test]-fit.offset[:,None]-fit.amplitude[:,None]*fringe)**2
    return free.mean(axis=1),shared.mean(axis=1)


def block_check(before,after,block):
    difference=np.array([(before-after)[block==b].mean() for b in np.unique(block)])
    if len(difference)<4:raise LgError('独立审核空间块不足')
    se=float(difference.std(ddof=1)/np.sqrt(len(difference)))
    relative=float(1-after.mean()/before.mean()) if before.mean()>1e-12 else 0.
    return {'before_mse':float(before.mean()),'after_mse':float(after.mean()),
        'relative_improvement':relative,'block_se':se,'block_count':len(difference),
        'passed':bool(relative>.002 and difference.mean()>3*se)}


def run_lg(cube,seed,height_nm,active,kernel,omega):
    if cube.ndim!=3 or cube.shape[:2]!=height_nm.shape or cube.shape[-1]!=len(seed):
        raise LgError('lg输入形状无效')
    raw=cube.reshape(-1,len(seed));initial=height_nm.ravel()/1000
    yy,xx=np.indices(cube.shape[:2]);fold=((xx//8+2*(yy//8))%4).ravel()
    blocks=((yy//8)*int(np.ceil(cube.shape[1]/8))+xx//8).ravel()
    good=np.isfinite(initial)&np.isfinite(raw).all(axis=1)&(raw.max(axis=1)<4095)
    train=np.flatnonzero(good&(fold<2))[::2]
    if len(train)<32:raise LgError('参考像素不足')
    fit=fit_motion(raw[train],seed,initial[train],kernel,active)
    decisions={'spectrum':{},'motion':{},'scale_policy':'GFDA-1 scale fixed; no certified scale correction',
        'losses':list(fit.losses),'motion_rank':fit.rank,
        'motion_rms_nm':float(np.sqrt(np.mean((fit.positions-seed)**2))*1000),
        'motion_max_nm':float(np.max(abs(fit.positions-seed))*1000)}
    for name,number in [('validation',2),('audit',3)]:
        selected=np.flatnonzero(good&(fold==number))
        before_free,before_shared=prediction(raw[selected],seed,initial[selected],kernel,fit.coefficients,omega)
        after_free,after_shared=prediction(raw[selected],fit.positions,initial[selected],kernel,fit.coefficients,omega)
        decisions['spectrum'][name]=block_check(before_free,before_shared,blocks[selected])
        decisions['motion'][name]=block_check(before_shared,after_shared,blocks[selected])
        decisions['motion'][name]['free_spectrum_effect']=block_check(before_free,after_free,blocks[selected])
    model_pass=all(r['passed'] for r in decisions['spectrum'].values())
    motion_pass=model_pass and all(r['passed'] for r in decisions['motion'].values())
    decisions.update(spectrum_accepted=model_pass,motion_accepted=motion_pass)
    positions=fit.positions if motion_pass else seed.copy()
    height=height_nm.copy()
    if model_pass:
        final=refine_heights(raw[good],positions,initial[good],kernel,fit.coefficients)
        height=np.full(len(raw),np.nan);height[good]=final.heights*1000
        height=height.reshape(height_nm.shape)
    return height,positions,fit.coefficients,decisions
