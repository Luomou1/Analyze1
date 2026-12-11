"""ModelFit原厂初始化：DA910/DC450、4A730、DBFD0/DB770。"""

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.metro.types import FloatArray

BUFFER_LENGTH: Final = 64
NOMINAL_INCREMENT: Final = np.pi/2
REPRESENTATIVE_TARGET: Final = 2000
INTENSITY_CONTRAST: Final = 25.5
SVD_ABSOLUTE_TOLERANCE: Final = np.finfo(np.float64).eps


@dataclass(frozen=True, slots=True)
class IntensityState:
    offset: FloatArray
    valid: NDArray[np.bool_]


def intensity_state(signals: FloatArray, peak_index: int = BUFFER_LENGTH//2,
                    threshold: float = INTENSITY_CONTRAST) -> IntensityState:
    """4A730的五点资格和一基绝对强度质心；不替换为FFT调制度资格。"""
    p = peak_index
    contrast = 2*np.abs(signals[:, p-1]-signals[:, p+1])
    contrast += np.abs(2*signals[:, p]-signals[:, p-2]-signals[:, p+2])
    background = signals.mean(axis=1, keepdims=True)
    weights = np.abs(signals-background)
    axis = np.arange(1, signals.shape[1]+1)
    with np.errstate(divide="ignore", invalid="ignore"):
        offset = (weights*axis).sum(axis=1)/weights.sum(axis=1)-signals.shape[1]//2
    return IntensityState(offset, contrast >= threshold)


def representative_indices(peaks: NDArray[np.int64], frames: int) -> NDArray[np.int64]:
    """先按全像素索引抽样，再执行严格的峰帧窗口资格；不先过滤有效列表。"""
    stride = max(1, len(peaks)//REPRESENTATIVE_TARGET)
    candidates = np.arange(len(peaks)//stride, dtype=np.int64)*stride
    p = peaks[candidates]
    return candidates[buffer_eligible(p, frames)]


def buffer_eligible(peaks: NDArray[np.int64], frames: int) -> NDArray[np.bool_]:
    """DA910/DDD70：右侧严格小于帧总数，不接受p=M-32。"""
    return (peaks >= BUFFER_LENGTH//2) & (peaks+BUFFER_LENGTH//2 < frames)


def spectrum_width(signals: FloatArray) -> float:
    """JMatrix正指数矩阵的广义逆，负频三点对数曲率；64为原厂常量。"""
    q = signals.shape[1]
    negative = np.arange(-(3*q//8), -(q//8)+1, dtype=float)
    bins = np.r_[negative, -.001, 0., .001, -negative[::-1]]
    axis = np.arange(1, q+1, dtype=float)
    matrix = np.exp(2j*np.pi*axis[:, None]*bins/q)
    u, singular, vh = np.linalg.svd(matrix, full_matrices=False)
    # Analysis.Core 228020/18D740：绝对epsilon，不是按最大奇异值缩放的rcond。
    inverse = np.zeros_like(singular)
    np.divide(1., singular, out=inverse, where=singular > SVD_ABSOLUTE_TOLERANCE)
    operator = (vh.conj().T*inverse)@u.conj().T
    coefficients = signals@operator.T
    magnitude = np.abs(coefficients[:, :len(negative)])
    peak = np.argmax(magnitude, axis=1)
    if np.any((peak == 0) | (peak == len(negative)-1)):
        raise ArithmeticError("原厂宽度初值的频谱峰位于边界，邻点读取尚未闭合，不能替代计算。")
    rows = np.arange(len(signals))
    left, middle, right = (np.log(magnitude[rows, peak+d]) for d in (-1, 0, 1))
    curvature = -.5*(left-2*middle+right)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        fraction = (right-left)/(4*curvature)
        weight = magnitude[rows, peak]*np.exp(curvature*fraction*fraction)
        omega = -(negative[peak]+fraction)*2*np.pi/64
        sigma = 64*omega/(2*np.pi)*np.sqrt(2*curvature)
        result = float(np.sum(weight*sigma)/np.sum(weight))
    if not np.isfinite(result):
        raise ArithmeticError("原厂三点对数曲率未形成有限包络宽度，不能使用其他初始化兜底。")
    return result


def model_length(sigma: float, delta: float = NOMINAL_INCREMENT) -> int:
    """DC450：2*round((sigma/名义增量)*(3π/4)/1.5)，接入方传入当前名义增量。"""
    value = sigma/delta*(3*np.pi/4)/1.5
    return 2*int(np.trunc(value+np.copysign(.5, value)))


def valid_frames(peaks: NDArray[np.int64], frames: int, length: int) -> NDArray[np.bool_]:
    """DC450的峰帧直方图：支持数>4、峰跨度>1；半开模型覆盖。"""
    half = length//2
    result = np.zeros(frames, dtype=bool)
    for frame in range(half, frames-half):
        selected = peaks[(peaks >= frame-half+1) & (peaks <= frame+half)]
        result[frame] = len(selected) > 4 and np.ptp(selected) > 1
    return result
