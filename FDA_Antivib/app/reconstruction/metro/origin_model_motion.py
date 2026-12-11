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
    valid = counts > 1
    alpha = np.ones(len(sc)); beta = np.zeros(len(sc))
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(yc * ss - ys * cross, determinant, out=alpha, where=valid)
        np.divide(ys * sc - yc * cross, determinant, out=beta, where=valid)
    error = np.where(valid, np.arctan2(-beta, alpha), 0.0)
    error[np.isnan(error)] = 0.0  # D96E0显式将NaN相位误差清零。
    prediction = alpha[None, :] * c + beta[None, :] * s
    residual = np.sum((prediction - y)**2, axis=0)
    epsilon = 0.01
    c2 = s * np.sin(epsilon) + c * np.cos(epsilon)
    s2 = s * np.cos(epsilon) - c * np.sin(epsilon)
    changed = np.sum((alpha[None, :] * c2 + beta[None, :] * s2 - y)**2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        confidence = np.where(valid, np.sqrt(counts*(changed-residual)/residual), 0.0)
    return FrameError(error, confidence, valid, counts.astype(np.int64), residual)


def finish_coordinates(time: FloatArray, valid: NDArray[np.bool_], confidence: FloatArray
                       ) -> tuple[FloatArray, float, FloatArray]:
    """DC930：有效帧相邻置信量加权平均、全部帧混合、累计；不禁止倒退。"""
    increments = np.r_[0., np.diff(time)]
    weight = confidence.copy()
    # DC450从half到M-half-1建立有效帧，D8EE0只会清除，末帧不可能有效。
    # 因此q[f+1]在这条路径内均有真实存储，不补造末帧的下一置信量。
    if valid[-1]:
        raise ArithmeticError("模型末帧标记违反DC450边界，无法读取相邻帧置信量。")
    product = confidence[:-1]*confidence[1:]
    weight[:-1][valid[:-1]] = np.where(product[valid[:-1]] > 1., 1., product[valid[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        average = float(np.sum(weight[valid]*increments[valid])/np.sum(weight[valid]))
    if not np.isfinite(average) or average == 0:
        raise ArithmeticError("ModelFit平均相位增量非有限或为零，无法进行原厂位置换算。")
    blended = (1-weight)*average+weight*increments
    return np.cumsum(blended), average, weight
