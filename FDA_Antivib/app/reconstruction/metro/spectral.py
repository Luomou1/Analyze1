"""复用本项目 Metro 前端，在边界把一基诊断帧号转换为零基内核帧号。"""
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.high2g_new import reconstruct_high2g_new_spectrum
from app.reconstruction.high2g_new_config import High2GNewConfig, WindowPolicy, BandPolicy
from app.reconstruction.metro.config import AnalysisConfig
from app.reconstruction.metro.types import Progress
from app.reconstruction.spectrum import SpectrumResult


@dataclass(frozen=True, slots=True)
class SpectralFront:
    spectrum: SpectrumResult
    peaks: NDArray[np.int64]
    starts: NDArray[np.int64]
    status: NDArray[np.uint8]
    threshold: float
    bins: NDArray[np.int64]
    fit_points: NDArray[np.int64]


def reconstruct_front(cube: NDArray, config: AnalysisConfig,
                      progress: Progress | None = None) -> SpectralFront:
    """同一 FFT/拟合实现；内核的峰帧和窗口起点统一为零基。"""
    settings = High2GNewConfig(window_policy=WindowPolicy(config.window_policy.value),
        manual_window=config.manual_window, band_policy=BandPolicy(config.band_policy.value),
        bin_low=config.bin_low, bin_high=config.bin_high, modulation_percent=config.modulation_percent,
        native_gain=config.native_gain, quantize_peak=config.quantize_peak)
    front, details = reconstruct_high2g_new_spectrum(cube, config.step_um, config.start_um,
        config.maximum, config=settings,
        progress=(lambda n: progress(n, 'ModelFit 初始频谱')) if progress else None)
    peak_map = details['high2g_new_peak_frame_map']
    peaks = np.where(peak_map > 0, peak_map-1, 0)
    length = front.frame_count
    starts = peaks-length//2
    if settings.window_policy is WindowPolicy.FULL:
        starts = np.zeros_like(peaks)
    else:
        complete = (peaks > 0) & (starts >= 0) & (starts+length <= cube.shape[-1])
        starts = np.where(complete, starts, -1)
    return SpectralFront(front, peaks, starts, details['high2g_new_peak_status_map'],
        details['high2g_new_power_threshold'], details['high2g_new_search_bins'],
        details['high2g_new_fit_point_count_map'])
