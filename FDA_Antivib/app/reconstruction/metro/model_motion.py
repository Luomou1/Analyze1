"""ModelFit逐帧二参数相位误差与幅值二倍频偏差修正。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.metro.types import FloatArray


@dataclass(frozen=True, slots=True)
class FrameError:
    error_rad: FloatArray
    confidence: FloatArray
    valid: NDArray[np.bool_]
    counts: NDArray[np.int64]
    residual: FloatArray


def frame_error(cosine: FloatArray, sine: FloatArray, target: FloatArray,
                contribution: NDArray[np.bool_]) -> FrameError:
    """y=alpha*c+beta*s，公共转角atan2(-beta,alpha)，置信量不是概率。"""
    c = np.where(contribution, cosine, 0.0)
    s = np.where(contribution, sine, 0.0)
    y = np.where(contribution, target, 0.0)
    sc = np.sum(c * c, axis=0); ss = np.sum(s * s, axis=0)
    cross = np.sum(c * s, axis=0)
    yc = np.sum(y * c, axis=0); ys = np.sum(y * s, axis=0)
    determinant = sc * ss - cross**2
    counts = contribution.sum(axis=0)
    valid = (counts > 1) & (determinant > 1e-10 * np.maximum(sc * ss, 1e-100))
    alpha = np.ones(len(sc)); beta = np.zeros(len(sc))
    np.divide(yc * ss - ys * cross, determinant, out=alpha, where=valid)
    np.divide(ys * sc - yc * cross, determinant, out=beta, where=valid)
    error = np.where(valid, np.arctan2(-beta, alpha), 0.0)
    prediction = alpha[None, :] * c + beta[None, :] * s
    residual = np.sum((prediction - y)**2, axis=0)
    epsilon = 0.01
    c2 = s * np.sin(epsilon) + c * np.cos(epsilon)
    s2 = s * np.cos(epsilon) - c * np.sin(epsilon)
    changed = np.sum((alpha[None, :] * c2 + beta[None, :] * s2 - y)**2, axis=0)
    denominator = np.maximum(residual, np.finfo(float).eps * np.maximum(np.sum(y * y, axis=0), 1.0))
    confidence = np.where(valid, np.sqrt(np.maximum(0.0, counts * (changed - residual) / denominator)), 0.0)
    return FrameError(error, confidence, valid, counts.astype(np.int64), residual)


def adjust_amplitude(amplitude: FloatArray, background: FloatArray, phase: FloatArray,
                     contribution: NDArray[np.bool_], confidence: FloatArray) -> FloatArray:
    """以M/D0拟合1、cos(2phi)、sin(2phi)，限制幅值尺度在0.9～1.1。"""
    total = np.zeros(len(amplitude)); counts = np.zeros(len(amplitude))
    ratio = amplitude / np.maximum(background, 1e-100)
    design = np.column_stack((np.ones(len(phase)), np.cos(2 * phase), np.sin(2 * phase)))
    for frame in range(contribution.shape[1]):
        mask = contribution[:, frame] & (background > 0) & np.isfinite(ratio)
        indices = np.flatnonzero(mask)
        if len(indices) < 4 or indices[-1] - indices[0] <= 1:
            continue
        selected = design[mask]
        coefficients, _, rank, _ = np.linalg.lstsq(selected, ratio[mask], rcond=None)
        if rank < 3 or abs(coefficients[0]) < 1e-12:
            continue
        total[mask] += selected @ coefficients / coefficients[0]
        counts[mask] += 1
    scale = np.ones(len(amplitude))
    np.divide(total, counts, out=scale, where=counts > 0)
    observed = confidence > 0
    exponent = min(1.0, 0.04 * float(confidence[observed].mean())) if observed.any() else 0.0
    return amplitude / np.clip(np.abs(scale), 0.9, 1.1)**exponent
