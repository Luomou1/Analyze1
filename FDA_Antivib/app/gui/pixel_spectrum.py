"""单像素完整频谱展示；投影背景与正式反演结果分开绘制。"""
from typing import Final

import numpy as np
from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties
from numpy.typing import NDArray

from app.reconstruction.gfda_diagnostics import PixelDiagnostic
from app.reconstruction.gfda_inverse import projection_weights
from app.reconstruction.spectrum import FloatArray

PROJECTION_BLOCK_SIZE: Final = 256
TAU: Final = 2.0 * np.pi


def project_full_spectrum(signal: FloatArray, positions: FloatArray,
                          k_axis: FloatArray) -> NDArray[np.complex128]:
    """在实际坐标上计算正指数投影，仅供全频段查看，不参与相位拟合。"""
    step = np.pi / (len(signal) * k_axis[1])
    weighted = signal * projection_weights(positions, step)
    spectrum = np.empty(len(k_axis), dtype=np.complex128)
    # 完整频带的非均匀基函数不保证可逆，不能扩展正式SVD反演带。
    # 按频率分块投影，避免长扫描生成完整的帧数×频点数复矩阵。
    coords = positions - positions[0]
    for start in range(0, len(k_axis), PROJECTION_BLOCK_SIZE):
        band = k_axis[start:start + PROJECTION_BLOCK_SIZE]
        spectrum[start:start + len(band)] = weighted @ np.exp(2j * coords[:, None] * band)
    spectrum[0] = 0.
    return spectrum


def draw_pixel_spectrum(amp_axes: Axes, phase_axes: Axes, payload: PixelDiagnostic,
                        font: FontProperties, *, full_gfda: bool,
                        amplitude_title: str) -> None:
    """保留反演源谱、K0和实际拟合带，并按需叠加完整投影背景。"""
    k = np.asarray(payload['k_x'], dtype=np.float64)
    fit_band = np.asarray(payload.get('fit_k_x', []))
    projection = None
    if full_gfda and len(payload['signal_x']) >= 3:
        projection = project_full_spectrum(
            np.asarray(payload['signal_dc_y'], dtype=np.float64),
            np.asarray(payload['signal_x'], dtype=np.float64), k,
        )

    amp_axes.clear()
    if projection is not None:
        amp_axes.plot(k, np.abs(projection) * 2 / payload['fft_length'],
                      color='#6b8796', linewidth=1., linestyle='--',
                      label='全频段投影谱（仅供查看）')
    amp_axes.plot(k, payload['amplitude_y'], color='black', linewidth=1.2,
                  label='反演源频带' if full_gfda else None)
    amp_axes.scatter([payload['k0_x']], [payload['k0_y']], color='red', zorder=3)
    amp_axes.annotate(f"k0={payload['k0_x']:.3f}", (payload['k0_x'], payload['k0_y']),
                      xytext=(12, -24), textcoords='offset points', color='red')
    if full_gfda:
        if fit_band.size:
            amp_axes.axvspan(fit_band[0], fit_band[-1], alpha=.12, color='orange',
                             label='实际拟合频带')
        amp_axes.legend(prop=font, fontsize=8, loc='best')
    amp_axes.set_title(amplitude_title, fontproperties=font)
    amp_axes.set_ylabel('相对振幅 (a.u.)', fontproperties=font)

    phase_axes.clear()
    if projection is not None:
        reference = payload['reference_origin_um'] - payload['signal_x'][0]
        centered = projection * np.exp(-2j * k * reference)
        phase = np.angle(centered) / TAU
        phase[np.abs(centered) == 0] = np.nan
        phase_axes.plot(k, phase, color='#6b8796', linewidth=.8, linestyle='--',
                        label='全频段投影相位（中心化）')
    if 'phase_original_y' in payload:
        phase_axes.plot(k, np.asarray(payload['phase_original_y']) / TAU,
                        color='#9a9a9a', linewidth=.8, label='原扫描参考')
    phase_axes.plot(k, np.asarray(payload['phase_raw_y'], dtype=np.float32) / TAU,
                    color='#9467bd', linewidth=1.2, label='拟合使用的中心化参考')
    if fit_band.size:
        phase_axes.axvspan(fit_band[0], fit_band[-1], alpha=.12, color='orange',
                           label='实际拟合频带')
    phase_axes.legend(prop=font, fontsize=8, loc='best')
    phase_axes.set_title('全频段包裹相位（非全频段拟合）', fontproperties=font)
    phase_axes.set_ylabel('相位 (cycles)', fontproperties=font)
    for axes in (amp_axes, phase_axes):
        axes.set_xlabel('波数 k (rad/um)', fontproperties=font)
        finite_k = k[np.isfinite(k)]
        upper = float(np.max(finite_k)) if finite_k.size else 1.
        axes.set_xlim(0., max(upper, 1e-9))
