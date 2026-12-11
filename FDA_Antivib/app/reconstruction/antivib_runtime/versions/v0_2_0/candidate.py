"""第六轮四预设：独立统计后端、原公共偏置前端及联合统计优化。"""
from dataclasses import dataclass

import numpy as np

from app.reconstruction.antivib_runtime.versions.v0_2_0.dc import improve as original_dc
from app.reconstruction.antivib_runtime.versions.v0_2_0.noise import estimate
from app.reconstruction.antivib_runtime.versions.v0_2_0.pixel import profile,recover
from app.reconstruction.antivib_runtime.versions.v0_2_0.joint import learn_source,fit_motion
from app.reconstruction.antivib_runtime.timedomain import profile as old_profile


@dataclass(frozen=True,slots=True)
class ShotFit:
    heights: np.ndarray
    positions: np.ndarray
    coefficients: np.ndarray
    wave: object
    background: np.ndarray
    law: object
    prediction_raw: np.ndarray


def improve(raw,step,training,kernel,seed_z,seed_h,seed_q,*,kind):
    z,h,q = seed_z.copy(),seed_h.copy(),seed_q.copy()
    wave = kernel.waveform(q)
    initial_prediction = old_profile(raw,z,h,wave)[0]
    law = estimate(raw,initial_prediction,training)
    background = np.zeros(raw.shape[1])
    if kind=='shot_backend_dc':
        fitted = original_dc(raw,step,training,kernel,z,h,cycles=3,photometric=True)
        z,h,q,wave,background = (fitted.recovered.positions,fitted.recovered.heights,
                               fitted.coefficients,fitted.wave,fitted.background)
    elif kind in ('shot_joint','shot_joint_dc'):
        for _ in range(4):
            corrected = raw-background[None,:]
            q = learn_source(corrected[training],z,h[training],kernel,q,law,background)
            wave = kernel.waveform(q)
            z,h = fit_motion(corrected,step,z,h,wave,law,background,training)
            if kind=='shot_joint_dc':
                f = profile(corrected[training],z,h[training],wave,law,background)
                weight = f.sqrt_weight**2
                correction = np.sum(weight*(raw[training]-f.prediction),axis=0)/np.sum(weight,axis=0)
                time = np.column_stack((np.ones(len(z)),np.linspace(-1,1,len(z))))
                qt,_ = np.linalg.qr(time,mode='reduced')
                background = correction-qt@(qt.T@correction)
    elif kind!='shot_height':
        raise ValueError('未知异方差候选')
    corrected = raw-background[None,:]
    h = recover(corrected,z,h,wave,law,background)
    prediction = profile(corrected,z,h,wave,law,background).prediction+background[None,:]
    return ShotFit(h,z,q,wave,background,law,prediction)
