"""完整扫描的正两帧差分；窗口只读取真实连续样本。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.metro.errors import ErrorCode, MetroError


@dataclass(frozen=True, slots=True)
class PeakResult:
    frames: NDArray[np.int64]
    contrast: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class WindowSamples:
    signals: NDArray[np.float64]
    valid: NDArray[np.bool_]
    starts: NDArray[np.int64]


def find_peaks(signals: NDArray[np.floating], quantum: float = 0.0) -> PeakResult:
    """p=0,C=0；严格更大才更新，保存当前帧下标，不保存差分中点。"""
    values = np.asarray(signals, dtype=np.float64)
    difference = values[:, 2:] - values[:, :-2]
    if quantum > 0:
        difference = np.floor(difference / quantum) * quantum
    index = np.argmax(difference, axis=1)
    contrast = difference[np.arange(len(values)), index]
    positive = contrast > 0
    return PeakResult(np.where(positive, index + 2, 0).astype(np.int64),
                      np.where(positive, contrast, 0.0))


def extract_windows(signals: NDArray[np.floating], frames: NDArray[np.integer],
                    length: int) -> WindowSamples:
    """奇数窗口的参考位于floor(N/2)，上游保留原始扫描坐标。"""
    total = signals.shape[1]
    if length > total:
        raise MetroError(ErrorCode.SIGNAL, f"输入只有{total}帧，所选窗口需要{length}帧。")
    starts = frames.astype(np.int64) - length // 2
    valid = (starts >= 0) & (starts + length <= total) & (frames > 0)
    result = np.zeros((len(signals), length), dtype=np.float64)
    indices = starts[valid, None] + np.arange(length)
    result[valid] = np.take_along_axis(signals[valid], indices, axis=1)
    return WindowSamples(result, valid, np.where(valid, starts, -1))
