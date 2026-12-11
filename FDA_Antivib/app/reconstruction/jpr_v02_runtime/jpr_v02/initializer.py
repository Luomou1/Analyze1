"""只拟合最终保留的一个相位模型，删除v0.1用于研究的五模型竞争诊断。"""
from __future__ import annotations
import hashlib
import numpy as np
from scipy.signal import hilbert
import jpr_v01
from phase_error_diagnostics import prepare
from jpr_v02.config import Config
from jpr_v02.model import temporal_basis
from jpr_v02.height_basis import build as height_basis


def learn(raw: np.ndarray,step: float,shape: tuple[int,int],config: Config,basis_kind: str='dct'):
    """仅训练条纹学习载波/响应/共同相位，未知高度逐点独立，无已知面形。"""
    jpr_v01.verify_release();p,m=raw.shape;y,x=np.indices(shape)
    if x.size!=p or min(shape)<2:raise ValueError('空间形状不匹配')
    selected=np.linspace(0,p-1,min(512,p)).astype(int)
    xy=np.column_stack([x.ravel()/(shape[1]-1)*2-1,y.ravel()/(shape[0]-1)*2-1])
    side=((4*y//shape[0]+4*x//shape[1])%2==0).ravel();train=side[selected]
    q=prepare(raw[selected[train]],step,xy[selected[train]])['q_rad_per_um']
    small=prepare(raw[selected],step,xy[selected],q_override=q);z=small['z'];good=small['good']
    active=good[train].sum(axis=0)>=max(8,int(.1*train.sum()))
    width=config.fixed_width_um
    if config.width_mode!='fixed':
        signal=raw[selected[train]];power=np.maximum(abs(hilbert(signal-signal.mean(axis=1,keepdims=True),axis=1))**2-2*38.**2,0.)
        power*=good[train];h0=small['envelope_heights_um'][train]
        variance=np.sum(power*(z-h0[:,None])**2,axis=1)/np.maximum(power.sum(axis=1),1e-20)
        width=float(np.sqrt(2*np.median(variance)))
    if not np.isfinite(width) or width<step:raise ValueError('训练包宽度不足')
    basis_diagnostic={'basis':'nominal-z DCT or complete gauge nullspace'}
    if basis_kind=='height':
        if config.phase_rank is None or config.phase_rank<=0:raise ValueError('高度敏感基需要预设正秩')
        basis,basis_diagnostic=height_basis(z,active,small['envelope_heights_um'][train],q,width,config.phase_rank)
    else:basis=temporal_basis(z,active,config.phase_rank)
    matrices=[];targets=[];r=config.response_degree;evaluate=good&active[None,:]
    for index in np.flatnonzero(train):
        use=evaluate[index]
        if use.sum()<8:continue
        w=small['weight'][index,use];root=np.sqrt(w)
        design=np.column_stack([small['source'][index,use,:r],basis[use]])
        phase=small['phase'][index,use]
        design-=np.average(design,axis=0,weights=w);phase=phase-np.average(phase,weights=w)
        matrices.append(design*root[:,None]);targets.append(phase*root)
    if not matrices:raise ValueError('相位初值没有有效训练包')
    a=np.vstack(matrices);b=np.concatenate(targets);scale=np.linalg.norm(a,axis=0);usable=scale>1e-10
    coefficient=np.zeros(a.shape[1]);rank=0
    if usable.any():
        solved,_,rank,_=np.linalg.lstsq(a[:,usable]/scale[usable],b,rcond=1e-7)
        coefficient[usable]=solved/scale[usable]
    source=coefficient[:r];temporal=basis@coefficient[r:]
    full=prepare(raw,step,xy,q_override=q);allowed=full['good']&active[None,:]
    response=np.einsum('pmk,k->pm',full['source'][:,:,:r],source)
    corrected=full['phase']-response-temporal;weight=np.where(allowed,full['weight'],0.)
    total=weight.sum(axis=1);phase_offset=np.divide(np.sum(weight*corrected,axis=1),total,out=np.zeros(p),where=total>0)
    gauge_pixels=selected[train&(allowed[selected].sum(axis=1)>=8)]
    if len(gauge_pixels)<1:raise ValueError('初值相位规范没有支持')
    initial=full['envelope_heights_um'];modulo=-phase_offset/q
    gauge=float(np.angle(np.exp(1j*q*(initial[gauge_pixels]-modulo[gauge_pixels])).sum())/q)
    context={'q':q,'gauge':gauge,'source_coefficients':source,'temporal_phase':temporal,
        'training_pixels':selected[train],'weight':weight,'phase_data':full,'envelope_heights':initial}
    if basis_kind=='height':context['phase_basis_override']=basis
    diagnostic={'initializer_fits_one_model_only':True,'response_degree':r,'phase_basis_actual_rank':basis.shape[1],
        'phase_fit_retained_rank':int(rank),'width_moment_estimation_executed':config.width_mode!='fixed',
        'phase_basis':basis_diagnostic,'reference_pixels':len(selected),'training_pixels':int(train.sum()),
        'candidate_training_ids_sha256':hashlib.sha256(selected[train].astype('<i8').tobytes()).hexdigest(),
        'no_height_truth_or_surface_plane_used':True,'common_phase_not_mechanical_Z':True}
    return context,width,diagnostic
