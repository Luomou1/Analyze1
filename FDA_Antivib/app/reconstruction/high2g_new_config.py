"""High2G-new的Metro窗口、搜索频带及强度尺度配置。"""
from dataclasses import dataclass
from enum import StrEnum
from math import ceil, isfinite
from typing import Final, assert_never

import numpy as np
from numpy.typing import NDArray

WINDOW_SPAN_UM: Final = 4.56
NATIVE_KAPPA: Final = np.float32(6872000102400.)
NATIVE_FOURIER_GAIN: Final = np.float32(262144.)
NATIVE_WORD_POWER_FACTOR: Final = np.float32(256.)


class WindowPolicy(StrEnum):
    ADAPTIVE = 'adaptive'
    FIXED64 = 'fixed64'
    MANUAL = 'manual'
    FULL = 'full'


class BandPolicy(StrEnum):
    NARROW = 'narrow'
    WIDE = 'wide'
    MANUAL = 'manual'


@dataclass(frozen=True, slots=True)
class High2GNewConfig:
    window_policy: WindowPolicy = WindowPolicy.ADAPTIVE
    manual_window: int = 92
    band_policy: BandPolicy = BandPolicy.NARROW
    bin_low: int = 13
    bin_high: int = 20
    modulation_percent: float = 7.
    native_gain: float = 1.
    quantize_peak: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.native_gain) or self.native_gain <= 0:
            raise ValueError('High2G-new输入强度倍率必须为有限正数。')
        if not isfinite(self.modulation_percent) or not 0 <= self.modulation_percent <= 100:
            raise ValueError('High2G-new最小调制度必须在0～100%。')
        if self.manual_window < 10 or self.bin_low < 1 or self.bin_high <= self.bin_low:
            raise ValueError('High2G-new窗口至少10点，频带上下限必须有效。')

    def window_length(self, step_um: float, total_frames: int) -> int:
        if not isfinite(step_um) or step_um <= 0:
            raise ValueError('High2G-new需要有限正扫描步长。')
        match self.window_policy:
            case WindowPolicy.ADAPTIVE:
                # 与Metro相同：向上取整数，允许奇数N；容差避免浮点多取一帧。
                return max(10, ceil(WINDOW_SPAN_UM/step_um-1e-10))
            case WindowPolicy.FIXED64:
                return 64
            case WindowPolicy.MANUAL:
                return self.manual_window
            case WindowPolicy.FULL:
                return total_frames
            case unreachable:
                assert_never(unreachable)

    def search_bins(self, length: int) -> NDArray[np.int64]:
        match self.band_policy:
            case BandPolicy.NARROW:
                low, high = 13, 20
            case BandPolicy.WIDE:
                low, high = 1, (length-1)//2
            case BandPolicy.MANUAL:
                low, high = self.bin_low, self.bin_high
            case unreachable:
                assert_never(unreachable)
        if high >= length/2 or high-low < 2:
            raise ValueError(f'High2G-new的{length}点窗口不能使用bin {low}～{high}；请选择有效搜索频带。')
        return np.arange(low, high+1, dtype=np.int64)

    def power_threshold(self, maximum: float) -> float:
        # 原厂float32乘法顺序与Metro一致；读取层已恢复Mono12，不能再左移。
        m = np.float32(self.modulation_percent)
        raw = np.float32(np.float32(m*NATIVE_KAPPA)*m)
        gain = NATIVE_FOURIER_GAIN
        threshold = np.float32(raw/np.float32(gain*gain))
        if maximum > 255:
            threshold = np.float32(threshold*NATIVE_WORD_POWER_FACTOR)
        return float(threshold)/self.native_gain**2
