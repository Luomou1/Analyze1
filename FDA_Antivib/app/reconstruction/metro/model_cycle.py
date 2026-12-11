"""代表像素交替模型/公共帧相位求解，保留无观测帧的标识。"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import hilbert

from app.reconstruction.metro.model_math import fit_linear, residual_correction
from app.reconstruction.metro.model_motion import FrameError, adjust_amplitude, frame_error
from app.reconstruction.metro.spectral import Progress
from app.reconstruction.metro.config import AnalysisConfig
from app.reconstruction.metro.errors import ErrorCode, MetroError
from app.reconstruction.metro.types import FloatArray


@dataclass(frozen=True, slots=True)
class ModelScan:
    time: FloatArray
    sigma: float
    quadratic: float
    cubic: float
    confidence: FloatArray
    counts: FloatArray
    history: FloatArray
    residual: FloatArray


def sample_indices(peaks: np.ndarray, frames: int, length: int) -> np.ndarray:
    if length == frames:
        return np.broadcast_to(np.arange(frames), (len(peaks), frames))
    return peaks[:, None]-length//2+np.arange(length)


def initial_width(signals: FloatArray, delta: float) -> float:
    """本机初始化用解析包络二阶矩；不是原厂JMatrix频谱曲率初始化。"""
    centered = signals-np.median(signals, axis=1, keepdims=True)
    envelope = np.abs(hilbert(centered, axis=1))
    envelope = np.maximum(0., envelope-.01*envelope.max(axis=1, keepdims=True))
    axis = np.arange(signals.shape[1])*delta
    weight = np.maximum(envelope.sum(axis=1), 1e-100)
    mean = (envelope*axis).sum(axis=1)/weight
    variance = (envelope*(axis-mean[:, None])**2).sum(axis=1)/weight
    return float(np.clip(np.median(np.sqrt(variance)), delta, len(axis)*delta/4))


def estimate_motion(signals: FloatArray, peaks: np.ndarray, length: int,
                    config: AnalysisConfig, common_k0: float,
                    progress: Progress | None) -> ModelScan:
    frames = signals.shape[1]
    delta = 2*common_k0*config.step_um
    if not .05 < delta < np.pi-.05:
        raise MetroError(ErrorCode.MOTION, "ModelFit要求相邻帧名义相位在0.05～π−0.05 rad之间。")
    indices = sample_indices(peaks, frames, length)
    window = np.take_along_axis(signals, indices, axis=1)
    sigma = initial_width(window, delta)
    nominal = np.arange(frames)*delta
    time = nominal.copy()
    eta = np.zeros(len(signals))
    quadratic = cubic = 0.
    history: list[list[float]] = []
    last: FrameError | None = None
    for iteration in range(config.model_iterations):
        if progress:
            progress(20+int(45*iteration/config.model_iterations), f"ModelFit公共运动迭代 {iteration+1}")
        rho = time.copy()
        center = time[peaks]+eta
        fitted = fit_linear(window, time[indices], center, np.full(len(signals), sigma), quadratic, cubic)
        accepted = fitted.valid & (fitted.amplitude > 0)
        if accepted.sum() < 8:
            raise MetroError(ErrorCode.MOTION, "ModelFit可辨识代表像素不足8个。")
        correction = residual_correction(window, time[indices], fitted, quadratic, cubic)
        weights = np.where(accepted, fitted.amplitude, 0.)
        weight_sum = weights.sum()
        eta += np.clip(correction[:, 0], -2*np.pi, 2*np.pi)
        sigma = float(np.clip(sigma+np.sum(weights*correction[:, 1])/weight_sum, delta, length*delta/4))
        # 数值适配约束高阶漂移，防止病态局部拟合把扫描运动变成高阶模型。
        quadratic = float(np.clip(quadratic+np.sum(weights*correction[:, 3])/weight_sum, -.02, .02))
        cubic = float(np.clip(cubic+np.sum(weights*correction[:, 4])/weight_sum, -.003, .003))
        distance = time[None, :]-center[:, None]
        envelope = np.exp(-.5*(distance/sigma)**2)*accepted[:, None]
        local_slope = np.sum(envelope*correction[:, 2, None], axis=0)/(envelope.sum(axis=0)+1e-9)
        prefix = np.cumsum(local_slope)
        averaged = np.r_[prefix[0], (prefix[:-1]+prefix[1:])/2]
        active = envelope.sum(axis=0) > .01
        averaged -= averaged[active].mean()
        # 原厂阻尼r=0…10，末次1-r/9可为负；保持该迭代结构。
        time += delta*averaged*(1-iteration/9)
        rho = time.copy()
        center = time[peaks]+eta
        fitted = fit_linear(window, time[indices], center, np.full(len(signals), sigma), quadratic, cubic)
        x = time[None, :]-center[:, None]
        g = np.exp(-.5*(x/sigma)**2)
        angle = rho[None, :]+fitted.phase[:, None]+quadratic*x**2+cubic*x**3
        contribution = (np.abs(x) < 2.5*sigma) & fitted.valid[:, None]
        amplitude = (adjust_amplitude(fitted.amplitude, fitted.background, fitted.phase,
                     contribution, last.confidence) if config.model_adjust_amplitude and last is not None
                     else fitted.amplitude)
        cosine = amplitude[:, None]*g*np.cos(angle)
        sine = amplitude[:, None]*g*np.sin(angle)
        target = signals-fitted.background[:, None]-fitted.trend[:, None]*time
        last = frame_error(cosine, sine, target, contribution)
        if last.valid.sum() < 5:
            raise MetroError(ErrorCode.MOTION, "ModelFit空间相位覆盖不足，无法求公共帧误差。")
        updated = time+last.error_rad
        residual = np.unwrap(updated-nominal)
        updated = nominal+residual
        change = float(np.max(np.abs(updated-time)))
        history.append([iteration+1, change, float(np.mean(last.residual[last.valid]))])
        time = updated
        if change < .002:
            break
    if last is None:
        raise MetroError(ErrorCode.MOTION, "ModelFit未执行有效迭代。")
    # 公共运动有活塞和线性尺度自由度；以名义步进固定尺度，置信量控制尾部。
    increments = np.diff(time)
    average = float(np.mean(increments))
    trust = np.minimum(1., last.confidence[:-1]*last.confidence[1:])
    increments = trust*increments+(1-trust)*average
    if np.any(increments <= 0) or not np.isfinite(increments).all():
        raise MetroError(ErrorCode.MOTION, "ModelFit恢复轨迹发生倒退；此实现要求单调扫描。")
    normalized = np.r_[0., np.cumsum(increments)]
    normalized *= delta/float(np.mean(increments))
    return ModelScan(normalized, sigma, quadratic, cubic, last.confidence,
                     last.counts.astype(float), np.asarray(history), last.residual)
