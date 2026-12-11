"""GFDA-1：可选边界观测、原始恢复坐标和局部窗口频谱。"""
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict, assert_never

import numpy as np

from app.reconstruction.gfda_1_config import DEFAULT_BOUNDARY_FRAMES, Gfda1Config, Gfda1Frontend
from app.reconstruction.gfda_1_spectrum import WindowDetails, reconstruct_windowed
from app.reconstruction.gfda_calibration import Calibration
from app.reconstruction.gfda_phase import GfdaError
from app.reconstruction.gfda_reference import reference_coordinates
from app.reconstruction.gfda_scan import estimate_scan
from app.reconstruction.high2g import reconstruct_high2g
from app.reconstruction.high2g_new import reconstruct_high2g_new_spectrum
from app.reconstruction.spectrum import FloatArray, SpectrumResult, reconstruct_spectrum


class Gfda1Details(WindowDetails):
    gfda_applied: bool
    gfda_1_config: Gfda1Config
    gfda_1_frontend: str
    gfda_1_spectrum_mode: str
    gfda_1_fit_mode: str
    gfda_1_boundary_frames: int
    gfda_scan_k0: float
    gfda_initial_fft_length: int
    gfda_calibration: Calibration
    gfda_reference_range: np.ndarray
    gfda_reference_pixel_count: np.ndarray
    gfda_fit_residual: FloatArray
    scan_positions_raw_um: FloatArray
    scan_positions_estimated_raw_um: FloatArray
    scan_positions_used_um: FloatArray
    scan_step_raw_um: FloatArray
    scan_step_used_um: FloatArray
    scan_step_confidence: FloatArray
    scan_phase_estimated_rad: FloatArray
    scan_position_correction_um: FloatArray
    gfda_initial_height_um: FloatArray
    gfda_selection_height_um: FloatArray
    gfda_reference_plane_um: FloatArray
    gfda_spectrum_solver: str
    gfda_coordinate_policy: str
    gfda_window_size: int
    gfda_maximum: float
    gfda_nominal_step_um: float
    gfda_1_fft_length: int
    implementation_scope: str
    absolute_origin_verified: bool


def reconstruct_gfda_1(cube: FloatArray, step: float, start: float,
                        maximum: float, window_size: int,
                        config: Gfda1Config | None = None,
                        calibration_path: str | Path | None = None,
                        progress: Callable[[int], None] | None = None,
                        ) -> tuple[SpectrumResult, Gfda1Details]:
    """返回标准SpectrumResult，最终空间级次连接由共同High2G后端完成。"""
    config = config or Gfda1Config()
    # GFDA-1要求每次动态生成内部表，不能让外部表覆盖radius和边界可观测范围。
    if calibration_path is not None:
        raise GfdaError('GFDA-1 仅按本次扫描生成内部校正表，不接受外部校正文件。')
    if not np.isfinite([step, start, maximum]).all() or min(step, maximum) <= 0:
        raise GfdaError('GFDA-1 的起点必须有限，名义步长和强度上限必须为正。')
    initial_progress = (lambda n: progress(int(n*20/70))) if progress else None
    match config.frontend:
        case Gfda1Frontend.HIGH2G:
            initial = reconstruct_spectrum(cube, step, start, maximum,
                window_size=window_size, progress=initial_progress)
        case Gfda1Frontend.HIGH2G_NEW:
            initial, _ = reconstruct_high2g_new_spectrum(cube, step, start, maximum,
                progress=initial_progress)
        case unreachable:
            assert_never(unreachable)
    if not initial.valid.any():
        raise GfdaError('GFDA-1 初始前端没有有效像素。')
    carrier = float(initial.peak_bin[initial.valid].mean())*np.pi/(initial.frame_count*step)
    if np.ptp(initial.coarse_um[initial.valid])*2*carrier < 3*np.pi:
        raise GfdaError('GFDA-1 参考高度/空间相位覆盖不足。')
    height, _ = reconstruct_high2g(initial)
    reference = reference_coordinates(initial.coarse_um, height, initial.valid)
    boundary_frames = config.scan_boundary_frames(step, cube.shape[-1])
    if progress:
        progress(20)
    scan = estimate_scan(cube, reference.selection_um, initial.valid, step, carrier,
        start, None, (lambda n: progress(20+int(n*.4))) if progress else None,
        phase_reference_um=reference.phase_um, boundary_frames=boundary_frames,
        minimum_calibration_radius=(boundary_frames
                                    if boundary_frames > DEFAULT_BOUNDARY_FRAMES else None),
        smooth_positions=False)
    if progress:
        progress(60)
    front, windows = reconstruct_windowed(cube, scan.positions, step, maximum,
        window_size, config, (lambda n: progress(60+int(n*.2))) if progress else None)
    if not front.valid.any():
        raise GfdaError('GFDA-1 没有通过局部窗口/频谱/饱和检查的有效像素。')
    details: Gfda1Details = {'gfda_applied': True, 'gfda_1_config': config,
        'gfda_1_frontend': config.frontend.value,
        'gfda_1_spectrum_mode': config.spectrum_mode.value,
        'gfda_1_boundary_frames': boundary_frames, 'gfda_scan_k0': carrier,
        'gfda_initial_fft_length': initial.frame_count,
        'gfda_calibration': scan.calibration,
        'gfda_reference_range': np.asarray(scan.reference_range, dtype=int),
        'gfda_reference_pixel_count': scan.counts, 'gfda_fit_residual': scan.residual,
        'scan_positions_raw_um': start+np.arange(cube.shape[-1])*step,
        'scan_positions_estimated_raw_um': scan.raw_positions,
        'scan_positions_used_um': scan.positions,
        'scan_step_raw_um': np.diff(scan.raw_positions),
        'scan_step_used_um': np.diff(scan.positions),
        'scan_step_confidence': scan.confidence, 'scan_phase_estimated_rad': scan.phase,
        'scan_position_correction_um': scan.positions-(start+np.arange(cube.shape[-1])*step),
        'gfda_initial_height_um': height, 'gfda_selection_height_um': reference.selection_um,
        'gfda_reference_plane_um': reference.plane_um,
        'gfda_spectrum_solver': 'joint_real_fourier',
        'gfda_coordinate_policy': 'raw_recovered_positions',
        'gfda_1_fit_mode': config.fit_mode.value,
        'gfda_window_size': window_size, 'gfda_maximum': maximum,
        'gfda_nominal_step_um': step, 'gfda_1_fft_length': front.frame_count,
        'implementation_scope': f'GFDA-1 {config.frontend.value}初始前端；动态校正表、可靠区及前后{boundary_frames}帧对估计、累计恢复坐标不平滑；{config.spectrum_mode.value}窗口联合频谱；{config.fit_mode.value}最终拟合；共用High2G级次连接',
        'absolute_origin_verified': False,
        **windows}
    return front, details
