"""输入只在配置构造处解析；算法内核使用明确的单位和封闭选项。"""

from dataclasses import dataclass
from enum import StrEnum
from math import ceil, isfinite
from pathlib import Path
from typing import Final, assert_never

from app.reconstruction.metro.errors import ErrorCode, MetroError

REFERENCE_EXTENT_UM: Final = 4.56


class Algorithm(StrEnum):
    NORMAL = "normal"
    HIGH = "high"
    HIGH2G = "high2g"
    FDA = "fda"
    MODELFIT = "modelfit"
    ORIGINMODELFIT = "originmodelfit"
    GFDA = "gfda"



class WindowPolicy(StrEnum):
    ADAPTIVE = "adaptive"
    FIXED64 = "fixed64"
    MANUAL = "manual"
    FULL = "full"


class BandPolicy(StrEnum):
    NARROW = "narrow"
    WIDE = "wide"
    MANUAL = "manual"


class Encoding(StrEnum):
    U8 = "u8"
    MONO12_LEFT = "mono12_left"
    MONO12_RIGHT = "mono12_right"
    U16 = "u16"
    FLOAT = "float"


def adaptive_window(step_um: float) -> int:
    """保持71.25nm×64的FFT名义尺度，避免浮点边界多取一帧。"""
    if not isfinite(step_um) or step_um <= 0:
        raise MetroError(ErrorCode.CONFIG, "扫描步长必须为有限正数。")
    return max(10, ceil(REFERENCE_EXTENT_UM / step_um - 1e-10))


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    algorithm: Algorithm = Algorithm.HIGH2G
    step_um: float = 0.05
    start_um: float = 0.0
    window_policy: WindowPolicy = WindowPolicy.ADAPTIVE
    manual_window: int = 92
    band_policy: BandPolicy = BandPolicy.NARROW
    bin_low: int = 13
    bin_high: int = 20
    encoding: Encoding = Encoding.MONO12_LEFT
    maximum: float = 4095.0
    modulation_percent: float = 7.0
    native_gain: float = 1.0
    quantize_peak: bool = False
    calibration_path: Path | None = None
    model_iterations: int = 11
    model_candidates: int = 2000
    model_adjust_amplitude: bool = False
    remove_plane: bool = True

    def __post_init__(self) -> None:
        positive = (self.step_um, self.maximum, self.native_gain)
        if not all(isfinite(v) and v > 0 for v in positive) or not isfinite(self.start_um):
            raise MetroError(ErrorCode.CONFIG, "步长、满量程和强度倍率必须为有限正数。")
        if not isfinite(self.modulation_percent) or not 0 <= self.modulation_percent <= 100:
            raise MetroError(ErrorCode.CONFIG, "调制度必须在0～100%之间。")
        if self.manual_window < 10 or self.bin_low < 1 or self.bin_high <= self.bin_low:
            raise MetroError(ErrorCode.CONFIG, "窗口至少10点，频带上下限必须有效。")
        if self.algorithm is Algorithm.MODELFIT:
            if not 1 <= self.model_iterations <= 11 or self.model_candidates < 8:
                raise MetroError(ErrorCode.CONFIG, "ModelFit迭代为1～11，代表像素目标至少8。")

    def window_length(self, frame_count: int) -> int:
        match self.window_policy:
            case WindowPolicy.ADAPTIVE:
                return adaptive_window(self.step_um)
            case WindowPolicy.FIXED64:
                return 64
            case WindowPolicy.MANUAL:
                return self.manual_window
            case WindowPolicy.FULL:
                return frame_count
            case unreachable:
                assert_never(unreachable)
