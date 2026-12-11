"""共同光学相位+非理想响应的全M原始计数直接恢复，开发研究原型。"""
from __future__ import annotations
import numpy as np
from scipy.signal import hilbert
from phase_direct_recovery import recover
from raw_global_compiled import global_fit
from raw_signal_qualification import qualify


def learn_context(raw: np.ndarray, step: float, shape: tuple[int,int]) -> tuple[dict,float,dict]:
    """训练相位、响应及包络宽度；未知表面每点独立，无已知平面。"""
    _,_,diagnostic=recover(raw,step,shape,keep_internal=True)
    context=diagnostic.pop('_internal');train=context['training_pixels'];z=np.arange(raw.shape[1])*step
    power=np.maximum(abs(hilbert(raw[train]-raw[train].mean(axis=1,keepdims=True),axis=1))**2-2*38.**2,0.)
    power*=context['phase_data']['good'][train]
    variance=np.sum(power*(z-context['phase_data']['envelope_heights_um'][train,None])**2,axis=1)/np.maximum(power.sum(axis=1),1e-20)
    width=float(np.sqrt(2*np.median(variance)))
    if not np.isfinite(width) or width<step:raise ValueError('训练包宽度不足')
    # 全域raw搜索不再依赖单个像素的相位包资格或错误粗高度。
    return context,width,diagnostic


def apply_context(raw: np.ndarray,step: float,context: dict,width: float) -> tuple[np.ndarray,np.ndarray,dict]:
    eligible,qualification=qualify(raw,step)
    z=np.arange(raw.shape[1])*step
    h,v,rms,minima,stationary=global_fit(np.ascontiguousarray(raw),z,eligible,context['q'],context['gauge'],
        np.ascontiguousarray(context['temporal_phase']),np.ascontiguousarray(context['source_coefficients']),width)
    finite=rms[v&np.isfinite(rms)]
    return h,v,{'raw_valid_residual_rms_median_counts':float(np.median(finite)) if len(finite) else None,
        'signal_qualification_passed_pixels':int(eligible.sum()),
        'signal_qualification_power_ratio_min_median_max':np.quantile(qualification['signal_power_ratio'],[0,.5,1]).tolist(),
        'signal_qualification_is_heuristic_not_FPR_certified':True,
        'raw_nonstationary_pixels':int((eligible&~stationary).sum()),'coarse_minima_maximum':int(minima.max()),
        'coarse_minima_median':float(np.median(minima[eligible])) if eligible.any() else None,
        'search_interval_um':[float(z[0]),float(z[-1])],'coarse_spacing_maximum_period_fraction':.25,
        'full_original_frame_count':len(z),'every_finite_coarse_profile_local_minimum_refined':True,
        'general_continuous_global_minimum_certified':False,'uncertainty_or_FPR_certified':False}


def recover_global(raw: np.ndarray,step: float,shape: tuple[int,int]) -> tuple[np.ndarray,np.ndarray,dict]:
    context,width,diagnostic=learn_context(raw,step,shape)
    h,v,raw_diagnostic=apply_context(raw,step,context,width)
    diagnostic.update(raw_diagnostic)
    diagnostic.update({'width_um':width,'final_reconstruction':'full-scan raw counts OLS, all finite coarse local minima',
        'gaussian_envelope_approximation':True,'spatial_height_smoothing':False,
        'common_phase_not_mechanical_Z':True,'formal_lg_passed':False,'innovation_proven':False})
    return h,v,diagnostic
