"""在raw计数联合更新固有相位/共同相位/宽度，像素高度与光度作Schur消元。"""
from __future__ import annotations
import numpy as np
from scipy.linalg import null_space
from raw_global_recovery import apply_context,learn_context
from raw_phase_branch import profile


def refine_context(raw: np.ndarray,step: float,context: dict,width: float,
                   iterations: int=8) -> tuple[dict,float,list]:
    """训练空间点内raw GN对照；不使用表面平面或基线，不保证联合收敛/创新。"""
    train=context['training_pixels'];signal=raw[train]
    h,valid,_=apply_context(signal,step,context,width)
    if valid.sum()<32:raise ValueError('raw联合精化训练有效点不足32')
    signal=signal[valid];h=h[valid];z=np.arange(raw.shape[1])*step;m=len(z)
    active=np.any(context['weight'][train]>0,axis=0);indices=np.flatnonzero(active)
    basis=np.zeros((m,len(indices)-2))
    basis[indices]=null_space(np.stack([np.ones(len(indices)),z[indices]-z[indices].mean()]))
    current={**context,'source_coefficients':context['source_coefficients'].copy(),
             'temporal_phase':context['temporal_phase'].copy()}
    time=np.linspace(-1,1,m);history=[]
    for iteration in range(iterations):
        cost,residual,jheight,amplitude=profile(signal,z,h,current,width)
        d=z-h[:,None];u=np.clip(d/3,-1,1)
        phase=current['q']*(d+current['gauge'])+current['temporal_phase']
        for k,c in enumerate(current['source_coefficients']):phase+=c*u**(k+1)
        envelope=np.exp(-.5*(d/width)**2);value=envelope*np.cos(phase)
        phase_derivative=-amplitude[:,None]*envelope*np.sin(phase)
        width_derivative=amplitude[:,None]*value*(d/width)**2
        matrices=[];targets=[];bg_tangents=[]
        for p in range(len(signal)):
            source=np.column_stack([phase_derivative[p]*u[p]**k for k in range(1,6)])
            global_j=np.column_stack([source,phase_derivative[p,:,None]*basis,width_derivative[p]])
            nuisance=np.column_stack([np.ones(m),time,value[p]])
            q,_=np.linalg.qr(nuisance,mode='reduced')
            global_j-=q@(q.T@global_j)
            j=jheight[p];info=float(j@j)
            if info<=1e-12:raise ValueError('raw精化高度信息为零')
            bg_tangents.append(global_j.copy())
            matrices.append(global_j-j[:,None]*(j@global_j/info))
            targets.append(residual[p]-j*(j@residual[p]/info))
        a=np.vstack(matrices);b=np.concatenate(targets)
        scales=np.linalg.norm(a,axis=0);good=scales>1e-10
        solved,_,rank,singular=np.linalg.lstsq(a[:,good]/scales[good],b,rcond=1e-7)
        delta=np.zeros(a.shape[1]);delta[good]=solved/scales[good]
        dh=np.array([jheight[p]@(residual[p]-bg_tangents[p]@delta)/(jheight[p]@jheight[p])
                     for p in range(len(signal))])
        dp=basis@delta[5:-1]
        grid=np.linspace(-.5,.5,101)
        ds=sum(delta[k]*grid**(k+1) for k in range(5))
        factor=min(1.,.05/max(float(np.max(abs(dh))),1e-20),
            .2/max(float(np.max(abs(dp))),1e-20),.2/max(float(np.max(abs(ds))),1e-20),
            .05/max(abs(float(delta[-1])),1e-20))
        before=float(np.mean(cost));accepted=False
        for backtrack in range(10):
            trial={**current,'source_coefficients':current['source_coefficients']+factor*delta[:5],
                   'temporal_phase':current['temporal_phase']+factor*dp}
            trial_width=width*np.exp(factor*delta[-1]);trial_h=h+factor*dh
            after=float(np.mean(profile(signal,z,trial_h,trial,trial_width)[0])) if (
                np.all(trial_h>z[0]) and np.all(trial_h<z[-1])) else np.inf
            if np.isfinite(after) and after<=before:
                accepted=True;break
            factor*=.5
        history.append({'iteration':iteration,'train_before_MSE_counts2':before,
            'train_after_MSE_counts2':after if accepted else before,
            'attempted_after_MSE_counts2':after if np.isfinite(after) else None,
            'accepted':accepted,'applied_fraction':factor if accepted else 0.,
            'attempted_fraction':factor,
            'global_numerical_rank':int(rank),'global_columns':int(good.sum()),
            'retained_condition':float(singular[0]/singular[rank-1]) if rank else None,
            'local_model_height_max_step_nm':float(np.max(abs(dh))*factor*1000) if accepted else 0.})
        if not accepted:break
        current=trial;width=float(trial_width);h=trial_h
        if abs(before-after)<1e-6:break
    return current,width,history


def recover_joint(raw: np.ndarray,step: float,shape: tuple[int,int],
                  iterations: int=40) -> tuple[np.ndarray,np.ndarray,dict]:
    """Hilbert仅作初值；最后在原始计数更新共同参数并完整扫描恢复。"""
    context,width,diagnostic=learn_context(raw,step,shape)
    updated,new_width,history=refine_context(raw,step,context,width,iterations)
    h,v,final=apply_context(raw,step,updated,new_width)
    stable=bool(history and history[-1]['accepted'] and
        abs(history[-1]['train_before_MSE_counts2']-history[-1]['train_after_MSE_counts2'])<1e-6)
    diagnostic.update(final)
    diagnostic.update({'raw_joint_history':history,'raw_joint_iteration_budget':iterations,
        'raw_joint_loss_stationarity_condition_met':stable,'raw_joint_budget_exhausted':len(history)==iterations and not stable,
        'width_before_after_um':[width,new_width],'global_convergence_certified':False,
        'final_reconstruction':'raw source/phase/width GN then full-scan profile height',
        'formal_lg_passed':False,'innovation_proven':False})
    return h,v,diagnostic
