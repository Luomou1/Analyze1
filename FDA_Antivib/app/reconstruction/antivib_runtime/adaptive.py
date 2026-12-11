"""Antivib-A：由实测光谱限定支持的共享复响应，独立时域高度与运动。"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from app.reconstruction.lg_core.model import Kernel, make_kernel
from app.reconstruction.antivib_runtime.timedomain import FloatArray, TimeFit, fit, profile, recover


@dataclass(frozen=True, slots=True)
class AdaptiveFit:
    recovered: TimeFit
    wave: CubicSpline
    coefficients: FloatArray


def learn_response(raw: FloatArray, z: FloatArray, heights: FloatArray,
                   kernel: Kernel, coefficients: FloatArray) -> FloatArray:
    """先剖除每像素背景/趋势；共享互谱带弱先验，拒绝以面形指标选系数。"""
    wave = kernel.waveform(coefficients)
    dimension = len(coefficients)
    normal = np.zeros((dimension, dimension))
    rhs = np.zeros(dimension)
    time = np.column_stack((np.ones(len(z)), np.linspace(-1, 1, len(z))))
    q, _ = np.linalg.qr(time, mode='reduced')
    for begin in range(0,len(raw),128):
        y = raw[begin:begin+128]
        h = heights[begin:begin+128]
        prediction, _, _, amplitude = profile(y,z,h,wave)
        residual = y-prediction
        rms = np.sqrt(np.mean(residual**2, axis=1))
        weight = np.minimum(1., np.median(rms)/np.maximum(rms, 1.))**2
        fields = kernel.fields(z[None,:]-h[:,None])
        fields -= np.einsum('ti,pik->ptk', q, np.einsum('ti,ptk->pik', q, fields))
        fields *= amplitude[:,None,None]
        centered = y-y@q@q.T
        normal += np.einsum('pti,ptj,p->ij',fields,fields,weight,optimize=True)
        rhs += np.einsum('pti,pt,p->i',fields,centered,weight,optimize=True)
    prior = np.r_[np.ones(kernel.count),np.zeros(kernel.count)]
    ridge = np.trace(normal)/dimension*.001
    return np.linalg.solve(normal+ridge*np.eye(dimension),rhs+ridge*prior)


def reconstruct(raw: FloatArray, step: float, wavelength: FloatArray, intensity: FloatArray,
                training: np.ndarray, na: float = .30, kernel: Kernel | None = None) -> AdaptiveFit:
    active = intensity > intensity.max()*1e-5
    low, high = np.flatnonzero(active)[[0,-1]]
    kernel = make_kernel(wavelength[low:high+1],intensity[low:high+1],na=na,count=8) if kernel is None else kernel
    coefficients = np.r_[np.ones(kernel.count),np.zeros(kernel.count)]
    wave = kernel.waveform(coefficients)
    recovered = fit(raw,step,wave,iterations=4,training=training,rebranch=False)
    for _ in range(3):
        coefficients = learn_response(raw[training],recovered.positions,recovered.heights[training],kernel,coefficients)
        wave = kernel.waveform(coefficients)
        recovered = fit(raw,step,wave,iterations=5,training=training,
                        seed=recovered.positions,initial=recovered.heights,rebranch=False)
    recovered = recover(raw,recovered.positions,recovered.heights,wave,recovered.losses,recovered.rank)
    return AdaptiveFit(recovered,wave,coefficients)
