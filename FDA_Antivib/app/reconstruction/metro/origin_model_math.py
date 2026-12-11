"""ModelFit四参数模型及五列线性化；无效方程不会产生伪高度。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.metro.types import FloatArray
from app.reconstruction.metro.origin_model_solver import solve_equations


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
    """构造正规方程后按原厂高斯消元求解，不增加条件数门槛或正则化。"""
    gram = np.einsum("nli,nlj->nij", columns, columns)
    rhs = np.einsum("nli,nl->ni", columns, target)
    return solve_equations(gram, rhs)


def fit_linear(signals: FloatArray, time: FloatArray, center: FloatArray,
               sigma: FloatArray, quadratic: float, cubic: float,
               weights: FloatArray | None = None) -> PixelFit:
    """I=D0+D1*t+g*(A*cos(theta)+B*sin(theta)); phi=atan2(-B,A)。"""
    x = time - center[:, None]
    g = np.exp(-0.5 * (x / sigma[:, None])**2)
    theta = time + quadratic * x**2 + cubic * x**3
    columns = np.stack((np.ones_like(theta), np.broadcast_to(time, theta.shape),
                        g * np.cos(theta), g * np.sin(theta)), axis=-1)
    design = columns if weights is None else columns*weights[:, :, None]
    target = signals if weights is None else signals*weights
    coefficients, valid = solve_columns(design, target)
    amplitude = np.hypot(coefficients[:, 2], coefficients[:, 3])
    phase = np.arctan2(-coefficients[:, 3], coefficients[:, 2])
    predicted = np.einsum("nli,ni->nl", columns, coefficients)
    return PixelFit(coefficients[:, 0], coefficients[:, 1], amplitude, phase,
                    center, sigma, predicted, valid)


def residual_correction(signals: FloatArray, time: FloatArray, fitted: PixelFit,
                        quadratic: float, cubic: float,
                        weights: FloatArray | None = None) -> FloatArray:
    """原厂五列分别修正中心、宽度、局部斜率及公共二/三次项。"""
    x = time - fitted.center[:, None]
    sigma = fitted.sigma[:, None]
    g = np.exp(-0.5 * (x / sigma)**2)
    theta = fitted.phase[:, None] + time + quadratic * x**2 + cubic * x**3
    cosine = fitted.amplitude[:, None] * g * np.cos(theta)
    sine = -fitted.amplitude[:, None] * g * np.sin(theta)
    columns = np.stack((cosine * x / sigma**2, cosine * x**2 / sigma**3,
                        sine * x, sine * x**2, sine * x**3), axis=-1)
    target = signals-fitted.predicted
    if weights is not None:
        columns = columns*weights[:, :, None]
        target = target*weights
    # 48030忽略Solve返回值；18E960已确认奇异失败时将输出向量清零。
    result, _ = solve_columns(columns, target)
    result[~fitted.valid] = 0.
    return result
