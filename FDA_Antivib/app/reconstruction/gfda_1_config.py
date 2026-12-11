"""GFDA-1 的初始前端、频谱窗口与独立最终拟合器快照。"""
from dataclasses import dataclass
from enum import StrEnum
from math import ceil
from typing import Final, assert_never

from app.reconstruction.gfda_phase import GfdaError

BOUNDARY_FRAME_OPTIONS: Final = (10, 20, 30)
DEFAULT_BOUNDARY_FRAMES: Final = 10
SELECTABLE_WINDOW_FRAMES: Final = 92


class Gfda1Frontend(StrEnum):
    HIGH2G = 'high2g'
    HIGH2G_NEW = 'high2g-new'


class Gfda1SpectrumMode(StrEnum):
    LOCAL = 'local'
    FULL = 'full'


class Gfda1FitMode(StrEnum):
    """GFDA-1 最终频谱相位拟合规则。"""

    PEAK = 'peak'
    HIGH2G_NEW = 'high2g-new'


@dataclass(frozen=True, slots=True)
class Gfda1Config:
    frontend: Gfda1Frontend = Gfda1Frontend.HIGH2G_NEW
    spectrum_mode: Gfda1SpectrumMode = Gfda1SpectrumMode.LOCAL
    fit_mode: Gfda1FitMode = Gfda1FitMode.PEAK
    boundary_frames: int = DEFAULT_BOUNDARY_FRAMES

    def __post_init__(self) -> None:
        if self.boundary_frames not in BOUNDARY_FRAME_OPTIONS:
            raise GfdaError('GFDA-1 参考组偏移仅支持 10、20、30 帧对。')

    def supports_boundary_selection(self, step_um: float, total_frames: int) -> bool:
        """额外偏移选项仅用于High2G-new的92帧局部窗口。"""
        return (self.frontend is Gfda1Frontend.HIGH2G_NEW
                and self.spectrum_mode is Gfda1SpectrumMode.LOCAL
                and self.window_length(step_um, total_frames) == SELECTABLE_WINDOW_FRAMES)

    def scan_boundary_frames(self, step_um: float, total_frames: int) -> int:
        return (self.boundary_frames if self.supports_boundary_selection(step_um, total_frames)
                else DEFAULT_BOUNDARY_FRAMES)

    def window_length(self, step_um: float, total_frames: int) -> int:
        match self.spectrum_mode:
            case Gfda1SpectrumMode.FULL:
                return total_frames
            case Gfda1SpectrumMode.LOCAL:
                match self.frontend:
                    case Gfda1Frontend.HIGH2G:
                        return 64
                    case Gfda1Frontend.HIGH2G_NEW:
                        return max(10, ceil(4.56/step_um-1e-10))
                    case unreachable:
                        assert_never(unreachable)
            case unreachable:
                assert_never(unreachable)
