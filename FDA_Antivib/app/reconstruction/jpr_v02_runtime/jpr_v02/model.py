"""同一raw前向模型的嵌套删减：响应阶数、相位子空间及包络宽度。"""
from __future__ import annotations
import numpy as np
from scipy.linalg import null_space
import jpr_v01
from raw_global_recovery import apply_context
from raw_phase_branch import profile
from jpr_v02.config import Config


def temporal_basis(z: np.ndarray,active: np.ndarray,rank: int|None) -> np.ndarray:
    """在实际支持帧的名义z坐标上取余弦基，剔除常数/线性规范后报告实际秩。"""
    indices=np.flatnonzero(active);n=len(indices)
    if n<8:raise ValueError('共同相位支持不足8帧')
    gauge=np.stack([np.ones(n),z[indices]-z[indices].mean()])
    if rank is None:local=null_space(gauge)
    elif rank==0:local=np.empty((n,0))
    else:
        requested=min(rank,n-2)
        u=(z[indices]-z[indices[0]])/(z[indices[-1]]-z[indices[0]])
        original=np.cos(np.pi*u[:,None]*np.arange(1,requested+1))
        q,_=np.linalg.qr(gauge.T,mode='reduced');projected=original-q@(q.T@original)
        left,singular,_=np.linalg.svd(projected,full_matrices=False)
        # 用投影前尺度阻止规范方向的舍入误差被重新归一化成可估计模式。
        retained=singular>1e-10*max(np.linalg.norm(original),1.)
        local=left[:,retained]
    basis=np.zeros((len(z),local.shape[1]));basis[indices]=local
    return basis


def initialize(context: dict,width: float,step: float,config: Config):
    """删去的初值系数同时清零；不能只限制后续更新而暗留高阶/高频成分。"""
    train=context['training_pixels'];z=np.arange(len(context['temporal_phase']))*step
    active=np.any(context['weight'][train]>0,axis=0)
    override=context.get('phase_basis_override')
    if override is None:basis=temporal_basis(z,active,config.phase_rank)
    else:
        basis=np.asarray(override,float)
        if (basis.ndim!=2 or basis.shape[0]!=len(z) or not np.isfinite(basis).all()
                or np.max(abs(basis[~active]),initial=0)>1e-12
                or not np.allclose(basis.T@basis,np.eye(basis.shape[1]),atol=1e-10)
                or np.max(abs(np.ones(len(z))@basis),initial=0)>1e-10
                or np.max(abs(z@basis),initial=0)>1e-10):raise ValueError('给定共同相位子空间不满足规范')
    temporal=context['temporal_phase'].copy() if config.phase_rank is None and override is None else basis@(basis.T@context['temporal_phase'])
    current={**context,'source_coefficients':context['source_coefficients'][:config.response_degree].copy(),
             'temporal_phase':temporal}
    chosen=config.fixed_width_um if config.width_mode=='fixed' else width
    return current,chosen,basis


def fit(raw: np.ndarray,step: float,context: dict,width: float,config: Config):
    """每种消融相同训练像素、原始counts目标和预算；仅减少参数，不加补偿项。"""
    jpr_v01.verify_release()
    current,width,basis=initialize(context,width,step,config)
    r=config.response_degree;t=basis.shape[1];free_width=config.width_mode=='joint'
    dimensions=r+t+int(free_width);history=[]
    if dimensions==0:return current,width,history
    train=context['training_pixels'];signal=raw[train]
    h,valid,_=apply_context(signal,step,current,width)
    if valid.sum()<32:raise ValueError('简化模型训练有效点不足32')
    signal=signal[valid];h=h[valid];z=np.arange(raw.shape[1])*step;m=len(z);time=np.linspace(-1,1,m)
    for iteration in range(config.iterations):
        cost,residual,jheight,amplitude=profile(signal,z,h,current,width)
        d=z-h[:,None];u=np.clip(d/3,-1,1)
        phase=current['q']*(d+current['gauge'])+current['temporal_phase']
        for k,c in enumerate(current['source_coefficients']):phase+=c*u**(k+1)
        envelope=np.exp(-.5*(d/width)**2);value=envelope*np.cos(phase)
        phase_j=-amplitude[:,None]*envelope*np.sin(phase)
        width_j=amplitude[:,None]*value*(d/width)**2
        matrices=[];targets=[];tangents=[]
        for p in range(len(signal)):
            source=np.column_stack([phase_j[p]*u[p]**k for k in range(1,r+1)]) if r else np.empty((m,0))
            parts=[source,phase_j[p,:,None]*basis]
            if free_width:parts.append(width_j[p,:,None])
            global_j=np.column_stack(parts)
            nuisance=np.column_stack([np.ones(m),time,value[p]]);q,_=np.linalg.qr(nuisance,mode='reduced')
            global_j-=q@(q.T@global_j);j=jheight[p];info=float(j@j)
            if info<=1e-12:raise ValueError('高度剖面信息为零')
            tangents.append(global_j.copy());matrices.append(global_j-j[:,None]*(j@global_j/info))
            targets.append(residual[p]-j*(j@residual[p]/info))
        a=np.vstack(matrices);b=np.concatenate(targets);scales=np.linalg.norm(a,axis=0);good=scales>1e-10
        if not good.any():break
        solved,_,rank,singular=np.linalg.lstsq(a[:,good]/scales[good],b,rcond=1e-7)
        delta=np.zeros(dimensions);delta[good]=solved/scales[good]
        dh=np.array([jheight[p]@(residual[p]-tangents[p]@delta)/(jheight[p]@jheight[p]) for p in range(len(signal))])
        dp=basis@delta[r:r+t];dw=float(delta[-1]) if free_width else 0.
        grid=np.linspace(-.5,.5,101);ds=np.zeros_like(grid)
        for k in range(r):ds+=delta[k]*grid**(k+1)
        fraction=min(1.,.05/max(float(np.max(abs(dh))),1e-20),.2/max(float(np.max(abs(dp))),1e-20),
            .2/max(float(np.max(abs(ds))),1e-20),.05/max(abs(dw),1e-20))
        before=float(np.mean(cost));accepted=False
        for _ in range(10):
            trial={**current,'source_coefficients':current['source_coefficients']+fraction*delta[:r],
                   'temporal_phase':current['temporal_phase']+fraction*dp}
            trial_width=width*np.exp(fraction*dw);trial_h=h+fraction*dh
            after=float(np.mean(profile(signal,z,trial_h,trial,trial_width)[0])) if np.all((trial_h>z[0])&(trial_h<z[-1])) else np.inf
            if np.isfinite(after) and after<=before:accepted=True;break
            fraction*=.5
        history.append({'iteration':iteration,'train_before_counts2':before,'train_after_counts2':after if accepted else before,
            'accepted':accepted,'applied_fraction':fraction if accepted else 0.,'global_parameter_columns':dimensions,
            'retained_numerical_rank':int(rank),'retained_condition':float(singular[0]/singular[rank-1]) if rank else None})
        if not accepted:break
        current=trial;width=float(trial_width);h=trial_h
        if abs(before-after)<1e-6:break
    return current,width,history
