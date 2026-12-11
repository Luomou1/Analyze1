"""共同复谱的周期模板与逐像素计数加权高度拟合。"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from numba import njit, prange

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


@dataclass(frozen=True, slots=True)
class Template:
    frequency: FloatArray
    source: ComplexArray
    period: float
    spacing: float
    values: FloatArray
    slopes: FloatArray


def build_template(frequency: FloatArray, source: ComplexArray, period: float,
                   spacing: float = .001) -> Template:
    """仅预计算原谱的周期波形，不平滑图像/高度；Hermite 插值保留相位。"""
    size = int(np.ceil(period / spacing))
    delta = period / size
    position = np.arange(size + 1) * delta
    phase = np.exp(1j * position[:, None] * frequency)
    basis = source[:,None]
    values = np.ascontiguousarray((phase @ basis).real)
    slopes = np.ascontiguousarray((phase @ (1j * frequency[:, None] * basis)).real)
    return Template(frequency, source, period, delta, values, slopes)


@njit(parallel=True)
def _kernel(raw,axis,tilt,x,y,initial,values,slopes,period,spacing,maxiter):
    pixels,frames=raw.shape
    height=np.empty(pixels)
    singular=np.zeros(pixels,np.bool_)
    for p in prange(pixels):
        wave=np.empty(frames);derivative=np.empty(frames);weight=np.empty(frames)
        mean=0.
        for n in range(frames):
            mean+=raw[p,n]
        mean/=frames
        for n in range(frames):
            weight[n]=1./max(mean,1.)
        estimate=initial[p]
        last_update=np.nan
        for iteration in range(maxiter):
            sum_weight=0.;sum_wave=0.;sum_target=0.;sum_derivative=0.
            for n in range(frames):
                delay=axis[n]+x[p]*tilt[0,n]+y[p]*tilt[1,n]-estimate
                position=(delay%period)/spacing
                index=min(int(position),values.shape[0]-2)
                a=position-index;a2=a*a;a3=a*a*a
                f=((2*a3-3*a2+1)*values[index,0]+(a3-2*a2+a)*spacing*slopes[index,0]
                   +(-2*a3+3*a2)*values[index+1,0]+(a3-a2)*spacing*slopes[index+1,0])
                fp=((6*a2-6*a)/spacing*values[index,0]+(3*a2-4*a+1)*slopes[index,0]
                    +(-6*a2+6*a)/spacing*values[index+1,0]+(3*a2-2*a)*slopes[index+1,0])
                wave[n]=f;derivative[n]=fp
                w=weight[n]
                sum_weight+=w
                sum_wave+=w*f
                sum_derivative+=w*fp
                sum_target+=w*raw[p,n]
            wave_mean=sum_wave/sum_weight
            target_mean=sum_target/sum_weight
            derivative_mean=sum_derivative/sum_weight
            wave_variance=0.;cross_target=0.;cross_derivative=0.
            for n in range(frames):
                w=weight[n]
                centered=wave[n]-wave_mean
                wave_variance+=w*centered*centered
                cross_target+=w*centered*(raw[p,n]-target_mean)
                cross_derivative+=w*centered*(derivative[n]-derivative_mean)
            if wave_variance<=0.:
                singular[p]=True
                estimate=np.nan
                break
            amplitude=cross_target/wave_variance
            background=target_mean-amplitude*wave_mean
            projected_slope=-amplitude*cross_derivative/wave_variance
            info=0.;score=0.
            for n in range(frames):
                predicted=background+wave[n]*amplitude
                residual=raw[p,n]-predicted
                # 直接累计正交导数的平方，避免“大信息量−大投影量”的消减。
                orthogonal=(-amplitude*(derivative[n]-derivative_mean)
                                    -projected_slope*(wave[n]-wave_mean))
                info+=weight[n]*orthogonal*orthogonal
                score+=weight[n]*orthogonal*residual
                weight[n]=1./max(predicted,1.)
            if info<=1e-15 or amplitude<=0.:
                estimate=np.nan
                break
            update=score/info
            last_update=update
            estimate+=min(max(update,-.025),.025)
            if abs(update)<1e-7 and iteration>=2:
                break
        height[p]=estimate if abs(last_update)<1e-7 else np.nan
    return height,singular


def refine_height(raw, axis, tilt, x, y, initial, template):
    """对每个像素独立精修高度，缺少可辨识的正调制度时保留缺测。"""
    height, singular = _kernel(
        np.ascontiguousarray(raw), np.ascontiguousarray(axis), np.ascontiguousarray(tilt),
        np.ascontiguousarray(x), np.ascontiguousarray(y), np.ascontiguousarray(initial),
        template.values, template.slopes, template.period, template.spacing, 24)
    if singular.any():
        raise np.linalg.LinAlgError('像素模板的加权方差为零')
    return height
