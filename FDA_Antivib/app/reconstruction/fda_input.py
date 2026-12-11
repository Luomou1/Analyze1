"""Core输入约定：峰帧、方向统一、局部窗口与环形桶，不插值或补零。"""
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.fda_config import FdaConfig
from app.reconstruction.spectrum import FloatArray


@dataclass(frozen=True, slots=True)
class FdaSamples:
    signals: FloatArray
    peak_frames: NDArray[np.int64]
    valid: NDArray[np.bool_]
    base_frames: NDArray[np.int64]
    count: int
    sample_frames: NDArray[np.int64]


def prepare_samples(block: FloatArray, step: float, config: FdaConfig,
                    peaks: FloatArray | None = None,
                    input_valid: NDArray[np.bool_] | None = None) -> FdaSamples:
    """缺峰时仅采用原厂I[n]-I[n-2]>8的正差值回退，不称为包络峰。"""
    saved = block.shape[-1]
    total = saved if config.total_frames is None else config.total_frames
    count = saved if config.window_length is None else config.window_length
    if total < saved or count > saved:
        raise ValueError('FDA分析窗口超过保存样点，或总帧数小于保存桶数。')
    valid = np.ones(len(block), dtype=bool) if input_valid is None else input_valid.copy()
    positions = np.zeros(len(block), dtype=np.int64)
    if peaks is not None:
        finite = np.isfinite(peaks) & (peaks != np.iinfo(np.int32).max)
        valid &= finite
        positions[finite] = peaks[finite].astype(np.int64)
    elif total != saved:
        raise ValueError('环形桶输入需要原始扫描坐标中的峰帧图。')
    missing = (positions < 1) & valid
    if missing.any() and total == saved:
        difference = block[missing, 2:]-block[missing, :-2]
        index = np.argmax(difference, axis=1)
        positions[missing] = np.where(difference[np.arange(len(index)), index] > 8, index+2, 0)
    valid &= (positions >= 0) & (positions < total)
    reverse = step < 0 or config.scan_direction == -1
    half = count//2
    if total == saved:
        # 0x11630/0x11350：边界拷贝和p改写必须一起保留。
        early = positions < half
        late = ~early & (positions+half >= total)
        if reverse:
            starts = np.where(early, total-count, np.where(late, 0, positions+half-count+1))
            indices = starts[:, None]+np.arange(count-1, -1, -1)[None, :]
            positions = total-positions
        else:
            starts = np.where(early, 0, np.where(late, total-count, positions-half))
            indices = starts[:, None]+np.arange(count)[None, :]
            positive = positions > 0
            positions = np.where(early & positive, half,
                                 np.where(late & positive, total-half-1, positions))
        signals = np.take_along_axis(block, indices, axis=1)
    else:
        if saved & (saved-1) or count != saved:
            raise ValueError('原厂环形桶整理要求保存桶数为二次幂，且与分析窗口相等。')
        absolute = positions[:, None]-half+np.arange(count)[None, :]
        indices = absolute % saved
        if reverse:
            indices = indices[:, ::-1]
            within = (positions >= half) & (positions < total-half)
            positions = total-positions
            indices[~within] = np.arange(saved-1, -1, -1)
        else:
            within = (positions >= half) & (positions < total)
            indices[~within] = np.arange(saved)
        signals = np.take_along_axis(block, indices, axis=1)
    if total == count:
        base = np.full(len(block), half, dtype=np.int64)
    else:
        # ProcessPixel的上界严格小于，使用搬运函数改写后的p判断。
        valid &= (positions >= half) & (positions < total-half)
        base = positions.copy()
    coordinates = total-1-indices if reverse else indices
    if total != saved:
        # 环形桶索引不能当成物理帧坐标；有效窗口仍属于完整扫描位置。
        coordinates = positions[:, None]-half+np.arange(count)[None, :]
    return FdaSamples(signals, positions, valid, base, count, coordinates)
