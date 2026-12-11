"""GFDA：局部High2G参考、共同扫描运动估计、非均匀频谱及High2G后处理。"""
from collections.abc import Callable
from pathlib import Path

import numpy as np

from app.reconstruction.gfda_phase import GfdaError
from app.reconstruction.gfda_scan import estimate_scan
from app.reconstruction.gfda_metro_spectrum import reconstruct_nonuniform
from app.reconstruction.high2g import reconstruct_high2g
from app.reconstruction.spectrum import SpectrumResult
from app.reconstruction.gfda_reference import reference_coordinates
from app.reconstruction.gfda_inverse import source_bins

def reconstruct_gfda(cube: np.ndarray, step_um: float, start_um: float,
                     maximum: float, window_size: int, initial: SpectrumResult,
                     calibration_path: str | Path | None = None,
                     progress: Callable[[int], None] | None = None, *,
                     minimum_modulation: float = 7.) -> tuple[SpectrumResult, dict]:
    """载频建立物理尺度；当前不从待恢复运动中推断独立的绝对长度标定。"""
    if not np.isfinite(start_um):
        raise GfdaError("扫描起点必须为有限数值。")
    if not initial.valid.any():
        raise GfdaError("初始 High2G 无有效像素。")
    # 载频bin属于局部窗口，必须用局部FFT长度换算；总帧数只用于最终非均匀频谱。
    # 全扫描谱峰受非均匀步进影响，不能用它替换局部参考的运动尺度。
    carrier = float(initial.peak_bin[initial.valid].mean())*np.pi/(initial.frame_count*step_um)
    if np.ptp(initial.coarse_um[initial.valid])*2*carrier < 3*np.pi:
        raise GfdaError("参考高度/空间相位覆盖不足，无法估计共同扫描运动。")
    initial_height, _ = reconstruct_high2g(initial)
    reference = reference_coordinates(initial.coarse_um,initial_height,initial.valid)
    if progress:
        progress(20)
    scan = estimate_scan(cube, reference.selection_um, initial.valid, step_um, carrier,
                         start_um, calibration_path,
                         (lambda value: progress(20+int(value*.4))) if progress else None,
                         phase_reference_um=reference.phase_um)
    if progress:
        progress(60)
    bins = source_bins(cube.reshape(-1,cube.shape[-1]),scan.positions,step_um,window_size)
    front = reconstruct_nonuniform(cube, scan.positions, step_um, maximum, window_size,
                                   (lambda value: progress(60+int(value*.2))) if progress else None,
                                   bins=bins, minimum_modulation=minimum_modulation)
    if not front.valid.any():
        raise GfdaError("GFDA 没有通过频谱和饱和检查的有效像素。")
    for values in (front.coarse_um, front.phase, front.slope, front.intercept, front.peak_bin):
        values[~front.valid] = np.nan
    extras = {
        'gfda_applied': True, 'gfda_scan_k0': carrier,
        'gfda_initial_fft_length': initial.frame_count,
        'gfda_initial_carrier_source': 'high2g_local_spectrum',
        'gfda_calibration': scan.calibration,
        'gfda_reference_range': np.asarray(scan.reference_range, dtype=int),
        'gfda_reference_pixel_count': scan.counts,
        'gfda_fit_residual': scan.residual,
        'scan_positions_raw_um': start_um+np.arange(cube.shape[-1])*step_um,
        'scan_positions_estimated_raw_um': scan.raw_positions,
        'scan_positions_used_um': scan.positions,
        'scan_step_raw_um': np.diff(scan.raw_positions),
        'scan_step_used_um': np.diff(scan.positions),
        'scan_step_confidence': scan.confidence,
        'scan_phase_estimated_rad': scan.phase,
        'scan_position_correction_um': scan.positions-(start_um+np.arange(cube.shape[-1])*step_um),
        'gfda_initial_height_um': initial_height,
        'gfda_selection_height_um':reference.selection_um,
        'gfda_reference_plane_um':reference.plane_um,
        'gfda_inverse_bins':bins,
        'gfda_spectrum_solver':'joint_real_fourier',
        'gfda_coordinate_policy':'raw_estimate',
        'gfda_window_size': window_size,
        'gfda_maximum': maximum,
        'gfda_minimum_modulation': minimum_modulation,
        'gfda_nominal_step_um': step_um,
    }
    if progress:
        progress(80)
    return front, extras
