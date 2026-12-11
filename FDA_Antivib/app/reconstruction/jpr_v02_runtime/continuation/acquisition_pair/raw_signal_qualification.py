"""独立于候选高度的原始调制资格，拒绝常数/纯噪声；非FPR标定。"""
from __future__ import annotations
import numpy as np
from scipy.signal import detrend


def qualify(raw: np.ndarray,step_um: float) -> tuple[np.ndarray,dict]:
    """以全M一阶差分MAD估噪声，2..5 cycles/µm功率需超白噪声基准4倍。"""
    if raw.ndim!=2 or raw.shape[1]<16 or step_um<=0:
        raise ValueError('需要对应正步长的全部原始强度')
    finite=np.isfinite(raw).all(axis=1)
    safe=np.where(finite[:,None],raw,0.)
    differences=np.diff(safe,axis=1)
    median=np.median(differences,axis=1,keepdims=True)
    sigma=np.maximum(1.,np.median(abs(differences-median),axis=1)/(.6744897501960817*np.sqrt(2)))
    centered=detrend(safe,axis=1,type='linear');m=raw.shape[1]
    frequency=np.fft.rfftfreq(m,step_um);band=(frequency>2)&(frequency<5)
    if band.sum()<3:raise ValueError('可测空间载频带不足3频点')
    power=abs(np.fft.rfft(centered,axis=1))**2
    ratio=power[:,band].sum(axis=1)/(sigma*sigma*m*band.sum())
    good=finite&~np.any(raw>=4092,axis=1)&(ratio>4.)
    return good,{'signal_power_ratio':ratio,'estimated_sigma_counts':sigma,
        'threshold_noise_normalized_band_power_ratio':4.,'band_cycles_per_um':[2.,5.],
        'noise_estimator':'all-frame first-difference MAD/(0.67449 sqrt2); floor1count',
        'requires_majority_noise_dominated_differences':True,'false_positive_rate_certified':False,
        'uses_target_height_or_surface_shape':False}
