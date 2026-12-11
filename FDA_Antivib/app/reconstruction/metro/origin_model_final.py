"""48B50最终像素拟合：移动半开区间、边缘权重及标量中心修正。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.metro.origin_model_cycle import ModelScan
from app.reconstruction.metro.origin_model_initial import BUFFER_LENGTH, intensity_state
from app.reconstruction.metro.origin_model_math import PixelFit, fit_linear
from app.reconstruction.metro.origin_model_solver import native_clamp
from app.reconstruction.metro.types import FloatArray


@dataclass(frozen=True, slots=True)
class FinalFit:
    center: FloatArray
    phase: FloatArray
    amplitude: FloatArray
    background: FloatArray
    residual: FloatArray
    valid: NDArray[np.bool_]


def window_weights(centers: FloatArray, frame_valid: NDArray[np.bool_], length: int) -> FloatArray:
    """原厂先裁有效端点，跨度不足模型长度一半时放宽帧标记；不删内部孔洞。"""
    width = frame_valid.shape[1]
    half = length//2
    axis = np.arange(width)[None, :]
    rounded = np.trunc(centers+np.copysign(.5, centers)).astype(np.int64)
    begin = np.maximum(0, rounded-half)
    end = np.minimum(width-1, rounded+half)
    inside = (axis >= begin[:, None]) & (axis < end[:, None])
    inside &= np.abs(axis-centers[:, None]) < half
    endpoints = inside & frame_valid
    has = endpoints.any(axis=1)
    left = np.where(has, np.argmax(endpoints, axis=1), end)
    right = np.where(has, width-np.argmax(endpoints[:, ::-1], axis=1), end)
    fallback = right-left < length//2
    fallback &= inside.any(axis=1)
    left[fallback] = np.argmax(inside[fallback], axis=1)
    right[fallback] = width-np.argmax(inside[fallback, ::-1], axis=1)
    range_mask = (axis >= left[:, None]) & (axis < right[:, None]) & inside
    return np.where(range_mask, np.minimum(1., half-np.abs(axis-centers[:, None])), 0.)


def center_correction(signals: FloatArray, time: FloatArray, fitted: PixelFit,
                      quadratic: float, cubic: float, weights: FloatArray) -> FloatArray:
    """48B50只解一列中心导数；不是五列修正的第一项。"""
    x = time-fitted.center[:, None]
    sigma = fitted.sigma[:, None]
    g = np.exp(-.5*(x/sigma)**2)
    angle = fitted.phase[:, None]+time+quadratic*x*x+cubic*x*x*x
    derivative = weights*fitted.amplitude[:, None]*g*np.cos(angle)*x/sigma**2
    residual = weights*(signals-fitted.predicted)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sum(residual*derivative, axis=1)/np.sum(derivative*derivative, axis=1)


def fit_final(samples: FloatArray, peaks: NDArray[np.int64], scan: ModelScan,
              contrast_threshold: float) -> FinalFit:
    """最终拟合最多10轮；输出中心包括最后一次更新，幅相来自最后一次强度拟合。"""
    rows = len(samples)
    indices = peaks[:, None]-BUFFER_LENGTH//2+np.arange(BUFFER_LENGTH)
    local = scan.time[indices]
    base = scan.time[peaks]
    state = intensity_state(samples, threshold=contrast_threshold)
    eta = state.offset.copy()
    valid = state.valid.copy()
    phase, amplitude, background, mse = (np.full(rows, np.nan) for _ in range(4))
    active = valid.copy()
    for _ in range(10):
        selected = np.flatnonzero(active)
        if not len(selected):
            break
        fractional = BUFFER_LENGTH//2+eta[selected]/scan.average
        weights = window_weights(fractional, scan.valid_frames[indices[selected]], scan.length)
        fitted = fit_linear(samples[selected], local[selected], base[selected]+eta[selected],
                            np.full(len(selected), scan.sigma), scan.quadratic, scan.cubic, weights)
        change = center_correction(samples[selected], local[selected], fitted,
                                   scan.quadratic, scan.cubic, weights)
        # 48B50不检查Solve返回值，奇异时消费清零系数；不另加有限修正资格。
        phase[selected] = fitted.phase
        amplitude[selected] = fitted.amplitude
        background[selected] = fitted.background
        span = np.count_nonzero(weights, axis=1)
        mse[selected] = np.sum((weights*(samples[selected]-fitted.predicted))**2, axis=1)/(span+1)
        previous = eta[selected].copy()
        update = native_clamp(change, -2*np.pi, 2*np.pi)
        eta[selected] = native_clamp(eta[selected]+update, -scan.length//2*scan.average,
                                     scan.length//2*scan.average)
        active[selected] = np.abs(eta[selected]-previous) >= .001
    return FinalFit(base+eta, phase, amplitude, background, mse, valid)
