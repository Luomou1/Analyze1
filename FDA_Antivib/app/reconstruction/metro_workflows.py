"""把 Metro 独立数值链转换为本项目的 nm 结果，保留完整扫描和原点。"""
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.gfda_calibration import Calibration
from app.reconstruction.metro.errors import ErrorCode, MetroError
from app.reconstruction.high2g import reconstruct_high2g
from app.reconstruction.high2g_new import High2GNewDetails, reconstruct_high2g_new_spectrum
from app.reconstruction.high2g_new_config import High2GNewConfig
from app.reconstruction.metro_options import MetroOptions
from app.reconstruction.spectrum import SpectrumResult

ResultValue = NDArray | float | int | str | bool | Calibration | MetroOptions
Progress = Callable[[int], None]


def initial_front(cube: NDArray, step_um: float, start_um: float, maximum: float,
                  options: MetroOptions, progress: Progress | None = None) -> tuple[SpectrumResult, High2GNewDetails]:
    """GFDA-Metro 初始尺度固定局部窗口、窄带、倍率1和不量化。"""
    return reconstruct_high2g_new_spectrum(cube, step_um, start_um, maximum,
        config=High2GNewConfig(modulation_percent=options.modulation_percent), progress=progress)


def analyze_metro(cube: NDArray, step_um: float, mode: str, start_um: float,
                  maximum: float, progress: Progress | None = None,
                  common_k0: float | None = None, calibration_path: str | Path | None = None,
                  options: MetroOptions | None = None) -> dict[str, ResultValue]:
    """入口只负责接口适配；高度原点不去均值、不调平、不补常数。"""
    if common_k0 is not None:
        raise MetroError(ErrorCode.CONFIG, 'Metro 算法自动计算公共 K0，不接受手动 K0。')
    if cube.ndim != 3 or cube.shape[-1] < 10 or not cube.size or not np.isfinite(cube).all():
        raise MetroError(ErrorCode.INPUT, '输入须为至少10帧的有限 H×W×M 强度数组。')
    if not np.isfinite([step_um, start_um, maximum]).all() or min(step_um, maximum) <= 0:
        raise MetroError(ErrorCode.INPUT, '扫描步长和强度上限须为有限正数，起点须有限。')
    settings = options or MetroOptions()
    if mode in {'modelfit', 'originmodelfit'}:
        return analyze_model(cube, step_um, start_um, maximum, settings, progress, mode)
    if mode != 'gfda-metro':
        raise MetroError(ErrorCode.CONFIG, f'未知 Metro 工作流：{mode}')
    from app.reconstruction.gfda_metro import reconstruct_gfda
    initial, _ = initial_front(cube, step_um, start_um, maximum, settings,
        (lambda value: progress(int(value*20/70))) if progress else None)
    front, details = reconstruct_gfda(cube, step_um, start_um, maximum, 3, initial,
        calibration_path, progress, minimum_modulation=settings.modulation_percent)
    height, extras = reconstruct_high2g(front)
    k0 = float(front.peak_bin[front.valid].mean())*np.pi/(front.frame_count*step_um)
    result = {'h': front.coarse_um*1000, 'h_prime': height*1000,
        'heightMap': front.coarse_um*1000, 'heightMap_prime': height*1000,
        'phi0': front.phase, 'phi0_map': front.phase,
        'k0_value': k0, 'automatic_k0_value': k0, 'k0_source': 'automatic',
        'k0_index': int(round(k0*front.frame_count*step_um/np.pi)),
        'fft_length': front.frame_count, 'analysis_method': mode, 'analysis_mode': mode,
        'theta_map': front.coarse_um*2*k0, 'fit_slope_map': front.slope,
        'fit_intercept_map': front.intercept, 'peak_bin_map': front.peak_bin,
        'valid_band_start': front.bin_start, 'valid_band_end': front.bin_end,
        'reference_origin_um': front.reference_um, 'valid_mask': np.isfinite(height),
        'fringe_order_map': np.rint((height-front.coarse_um)*k0/np.pi),
        'absolute_origin_verified': False, 'metro_options': settings,
        'implementation_scope': 'Metro GFDA 局部High2G参考、完整实测帧联合非均匀频谱；原厂整图等价及绝对原点未认证'}
    result.update(extras)
    result.update(details)
    if progress:
        progress(100)
    return result


def preview_metro(cube: NDArray, step_um: float, maximum: float,
                  options: MetroOptions | None = None, progress: Progress | None = None,
                  mode: str = 'gfda-metro') -> dict[str, ResultValue]:
    """预览初始局部公共 K0；实际 GFDA 仍单独保存最终频谱的公共 K0。"""
    from app.reconstruction.high2g_new_diagnostics import preview_high2g_new
    settings = options or MetroOptions()
    config = settings.frontend if mode == 'modelfit' else High2GNewConfig(modulation_percent=settings.modulation_percent)
    result = preview_high2g_new(cube, step_um, maximum, 'exe', 3, progress, config)
    return {**result, 'analysis_method': mode}


def analyze_model(cube: NDArray, step_um: float, start_um: float, maximum: float,
                  settings: MetroOptions, progress: Progress | None,
                  mode: str = 'modelfit') -> dict[str, ResultValue]:
    """只在结果边界转换单位，保留模型的相位定义及公共运动尺度。"""
    from app.reconstruction.metro.config import AnalysisConfig, Algorithm, Encoding, WindowPolicy, BandPolicy
    front = settings.frontend
    config = AnalysisConfig(algorithm=Algorithm(mode), step_um=step_um, start_um=start_um,
        maximum=maximum, encoding=Encoding.U8 if maximum <= 255 else Encoding.MONO12_RIGHT,
        window_policy=WindowPolicy(front.window_policy.value), manual_window=front.manual_window,
        band_policy=BandPolicy(front.band_policy.value), bin_low=front.bin_low, bin_high=front.bin_high,
        modulation_percent=front.modulation_percent, native_gain=front.native_gain,
        quantize_peak=front.quantize_peak, model_iterations=settings.model_iterations,
        model_candidates=settings.model_candidates, model_adjust_amplitude=settings.model_adjust_amplitude,
        remove_plane=False)
    model_progress = (lambda n, _message: progress(n)) if progress else None
    if mode == 'originmodelfit':
        from app.reconstruction.metro.originmodelfit import reconstruct_model
        initial, _ = initial_front(cube, step_um, start_um, maximum, settings)
        if not initial.valid.any():
            raise MetroError(ErrorCode.SIGNAL, 'originmodelfit 无法从局部频谱估计公共K0。')
        k0 = float(initial.peak_bin[initial.valid].mean())*np.pi/(initial.frame_count*step_um)
        recovered = reconstruct_model(cube, config, model_progress, common_k0=k0)
        fft_length = initial.frame_count
    else:
        from app.reconstruction.metro.modelfit import reconstruct_model
        recovered = reconstruct_model(cube, config, model_progress)
        fft_length = recovered.front.frame_count
    if not np.isfinite(recovered.height_um).any():
        raise MetroError(ErrorCode.SIGNAL, 'ModelFit 重建后没有有效高度。')
    details = recovered.diagnostics
    phase = details['model_phase_rad']
    k0 = float(details['model_common_k0_rad_per_um'])
    result = {'h': recovered.coarse_um*1000, 'h_prime': recovered.height_um*1000,
        'heightMap': recovered.coarse_um*1000, 'heightMap_prime': recovered.height_um*1000,
        'phi0': phase, 'phi0_map': phase, 'k0_value': k0, 'automatic_k0_value': k0,
        'k0_source': 'automatic', 'k0_index': int(round(k0*fft_length*step_um/np.pi)),
        'fft_length': fft_length, 'analysis_method': mode, 'analysis_mode': mode,
        'valid_mask': np.isfinite(recovered.height_um), 'model_applied': True,
        'absolute_origin_verified': False, 'metro_options': settings,
        'height_role': '模型粗高度', 'phase_role': '模型拟合相位',
        'scan_confidence_domain': 'frame',
        'implementation_scope': ('originmodelfit 原厂链对齐及公共K0适配；固定64帧缓冲，保留独立模型窗口；原厂整图等价与绝对原点未认证'
            if mode == 'originmodelfit' else 'Metro ModelFit 本机适配链；保留Hilbert初值、原有数值约束和高度原点；未认证原厂等价')}
    result.update(details)
    if progress:
        progress(100)
    return result
