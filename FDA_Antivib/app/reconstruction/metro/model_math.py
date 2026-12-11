"""ModelFit四参数模型及五列线性化；无效方程不会产生伪高度。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.metro.types import FloatArray


@dataclass(frozen=True, slots=True)
class PixelFit:
    background: FloatArray
    trend: FloatArray
    amplitude: FloatArray
    phase: FloatArray
    center: FloatArray
    sigma: FloatArray
    predicted: FloatArray
    valid: NDArray[np.bool_]


def solve_columns(columns: FloatArray, target: FloatArray) -> tuple[FloatArray, NDArray[np.bool_]]:
    """归一化设计列后求小型正规方程，显式检查可辨识性。"""
    rows, _, width = columns.shape
    coefficients = np.full((rows, width), np.nan)
    valid = np.isfinite(columns).all(axis=(1, 2)) & np.isfinite(target).all(axis=1)
    selected = np.flatnonzero(valid)
    if not len(selected):
        return coefficients, valid
    c = columns[selected]; y = target[selected]
    norms = np.sqrt(np.sum(c * c, axis=1))
    normalized = c / np.maximum(norms[:, None, :], 1e-100)
    gram = np.einsum("nli,nlj->nij", normalized, normalized)
    good = (norms > 1e-12).all(axis=1) & (np.linalg.cond(gram) < 1e10)
    valid[selected[~good]] = False
    rhs = np.einsum("nli,nl->ni", normalized[good], y[good])
    coefficients[selected[good]] = np.linalg.solve(gram[good], rhs[..., None])[..., 0] / norms[good]
    return coefficients, valid


def fit_linear(signals: FloatArray, time: FloatArray, center: FloatArray,
               sigma: FloatArray, quadratic: float, cubic: float) -> PixelFit:
    """I=D0+D1*t+g*(A*cos(theta)+B*sin(theta)); phi=atan2(-B,A)。"""
    x = time - center[:, None]
    g = np.exp(-0.5 * (x / sigma[:, None])**2)
    theta = time + quadratic * x**2 + cubic * x**3
    columns = np.stack((np.ones_like(theta), np.broadcast_to(time, theta.shape),
                        g * np.cos(theta), g * np.sin(theta)), axis=-1)
    coefficients, valid = solve_columns(columns, signals)
    amplitude = np.hypot(coefficients[:, 2], coefficients[:, 3])
    phase = np.arctan2(-coefficients[:, 3], coefficients[:, 2])
    predicted = np.einsum("nli,ni->nl", columns, coefficients)
    return PixelFit(coefficients[:, 0], coefficients[:, 1], amplitude, phase,
                    center, sigma, predicted, valid)


def residual_correction(signals: FloatArray, time: FloatArray, fitted: PixelFit,
                        quadratic: float, cubic: float) -> FloatArray:
    """原厂五列分别修正中心、宽度、局部斜率及公共二/三次项。"""
    x = time - fitted.center[:, None]
    sigma = fitted.sigma[:, None]
    g = np.exp(-0.5 * (x / sigma)**2)
    theta = fitted.phase[:, None] + time + quadratic * x**2 + cubic * x**3
    cosine = fitted.amplitude[:, None] * g * np.cos(theta)
    sine = -fitted.amplitude[:, None] * g * np.sin(theta)
    columns = np.stack((cosine * x / sigma**2, cosine * x**2 / sigma**3,
                        sine * x, sine * x**2, sine * x**3), axis=-1)
    result, valid = solve_columns(columns, signals - fitted.predicted)
    result[~(valid & fitted.valid)] = 0.0
    return result
