"""按连续窗口起点分组，在真实扫描坐标上联合反演选定源频带。"""
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict, assert_never

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.gfda_1_config import Gfda1Config, Gfda1FitMode, Gfda1Frontend, Gfda1SpectrumMode
from app.reconstruction.gfda_inverse import source_bins, spectral_operator
from app.reconstruction.gfda_phase import GfdaError
from app.reconstruction.gfda_spectrum import SpectrumFit, fit_spectrum
from app.reconstruction.high2g_new import high2g_new_power_threshold, prepare_high2g_new_signals
from app.reconstruction.high2g_new_fit import fit_metro_phase
from app.reconstruction.spectrum import FloatArray, SpectrumResult, prepare_signals


class WindowDetails(TypedDict):
    gfda_inverse_bins: NDArray[np.int64]
    gfda_1_window_start_map: NDArray[np.int64]
    gfda_1_window_end_map: NDArray[np.int64]
    gfda_1_peak_frame_map: NDArray[np.int64]
    gfda_1_fit_point_count_map: NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class WindowSpectrum:
    bins: NDArray[np.int64]
    centered: NDArray[np.complex128]
    original: NDArray[np.complex128]
    reference_um: float


def fit_centered(spectra: NDArray[np.complex128], bins: NDArray[np.int64],
                 length: int, maximum: float, radius: int,
                 fit_mode: Gfda1FitMode) -> SpectrumFit:
    match fit_mode:
        case Gfda1FitMode.PEAK:
            return fit_spectrum(spectra, bins, 16*(.07*maximum)**2, radius)
        case Gfda1FitMode.HIGH2G_NEW:
            # 输入已按真实位置中心化。抵消Metro函数内部的名义中心移相，
            # 仅复用连续功率带、最多8点和float32加权规则，避免扣两次参考位置。
            restored = spectra*np.exp(2j*np.pi*bins*(length//2)/length)
            b, a, peak, valid, left, right, expanded, power = fit_metro_phase(
                restored, bins, high2g_new_power_threshold(maximum), length)
            return SpectrumFit(b, a, peak, valid, left, right, expanded, power)
        case unreachable:
            assert_never(unreachable)


def window_spectrum(raw: FloatArray, positions: FloatArray, start: int, length: int,
                    bins: NDArray[np.int64], step: float,
                    reference: float) -> WindowSpectrum:
    """诊断与正式计算共用同一窗口、坐标和正指数谱约定。"""
    signal = np.asarray(raw[start:start+length], dtype=float)
    coords = positions[start:start+length]
    original = (signal-np.median(signal))@spectral_operator(coords-coords[0], bins, step)
    k = bins*np.pi/(length*step)
    centered = original*np.exp(-2j*k*(reference-coords[0]))
    return WindowSpectrum(bins, centered, original, reference)


def reconstruct_windowed(cube: FloatArray, positions: FloatArray, step: float,
                         maximum: float, radius: int, config: Gfda1Config,
                         progress: Callable[[int], None] | None = None,
                         *, sensor_cube: FloatArray | None = None,
                         ) -> tuple[SpectrumResult, WindowDetails]:
    """完整扫描始终参与运动估计；本函数只改变每像素的频谱输入窗口。"""
    shape, total = cube.shape[:2], cube.shape[-1]
    length = config.window_length(step, total)
    if length > total:
        raise GfdaError(f'GFDA-1 需要至少{length}帧才能形成连续局部窗口。')
    flat = cube.reshape(-1, total)
    if sensor_cube is not None and sensor_cube.shape != cube.shape:
        raise GfdaError('原始传感器强度必须与频谱输入尺寸相同。')
    sensor = flat if sensor_cube is None else sensor_cube.reshape(flat.shape)
    starts = np.full(len(flat), -1, dtype=np.int64)
    peaks = np.zeros(len(flat), dtype=np.int64)
    input_valid = np.zeros(len(flat), dtype=bool)
    for begin in range(0, len(flat), 2048):
        block = np.asarray(flat[begin:begin+2048], dtype=float)
        end = begin+len(block)
        match config.frontend:
            case Gfda1Frontend.HIGH2G:
                _, peak = prepare_signals(block, np.arange(2, total//2))
            case Gfda1Frontend.HIGH2G_NEW:
                peak = prepare_high2g_new_signals(block, maximum, step).peak_frames
            case unreachable:
                assert_never(unreachable)
        peaks[begin:end] = peak
        match config.spectrum_mode:
            case Gfda1SpectrumMode.LOCAL:
                start = peak-length//2
            case Gfda1SpectrumMode.FULL:
                start = np.zeros(len(block), dtype=np.int64)
            case unreachable:
                assert_never(unreachable)
        complete = (start >= 0) & (start+length <= total)
        starts[begin:end] = np.where(complete, start, -1)
        input_valid[begin:end] = complete
    if not input_valid.any():
        raise GfdaError('GFDA-1 没有完整连续窗口；不会循环移位或补帧。')
    # 全图源谱先确定同一个物理频带，再换到局部N的频率网格。
    # 窗口间只改变实际观测坐标；所有像素仍共享同一bin尺度供High2G使用。
    source = source_bins(flat, positions, step, radius)
    low = max(1, int(np.floor(source[0]*length/total))-1)
    high = min((length-1)//2, int(np.ceil(source[-1]*length/total))+1)
    bins = np.arange(low, high+1, dtype=np.int64)
    b, a, carrier, power = (np.full(len(flat), np.nan) for _ in range(4))
    reference = np.full(len(flat), np.nan)
    valid = np.zeros(len(flat), dtype=bool)
    left, right, points = (np.zeros(len(flat), dtype=np.int64) for _ in range(3))
    processed = 0
    for start in np.unique(starts[input_valid]):
        rows = np.flatnonzero(input_valid & (starts == start))
        coords = positions[start:start+length]
        kernel = spectral_operator(coords-coords[0], bins, step)
        for begin in range(0, len(rows), 512):
            selected = rows[begin:begin+512]
            raw = np.asarray(flat[selected, start:start+length], dtype=float)
            signals = raw-np.median(raw, axis=1, keepdims=True)
            # 局部窗口中心对应真实样点；完整模式按每像素峰帧参考。
            ref_frames = np.clip(peaks[selected], start, start+length-1)
            refs = positions[ref_frames]
            spectra = (signals@kernel)*np.exp(-2j*np.pi*bins[None, :]
                *(refs-coords[0])[:, None]/(length*step))
            fit = fit_centered(spectra, bins, length, maximum, radius, config.fit_mode)
            # 光度校正后的强度单位仍供调制度阈值使用；饱和是采集时的状态，
            # 不能把(I-b)/g后的合法大值误当饱和，也不能解除原始饱和标记。
            original = sensor[selected, start:start+length]
            ok = fit.valid & ~np.any(original >= maximum, axis=1)
            b[selected], a[selected], carrier[selected] = fit.slope, fit.intercept, fit.peak
            power[selected], reference[selected] = fit.power.max(axis=1), refs
            valid[selected] = ok
            left[selected], right[selected] = fit.left, fit.right
            points[selected] = np.where(ok, np.isfinite(fit.unwrapped).sum(1), 0)
            processed += len(selected)
            if progress:
                progress(int(100*processed/input_valid.sum()))
    b[~valid], a[~valid], carrier[~valid] = np.nan, np.nan, np.nan
    coarse = reference+b*length*step/(2*np.pi)
    phase = a+b*carrier
    arrays = [v.reshape(shape) for v in (coarse, phase, b, a, carrier, power, valid, left, right, reference)]
    front = SpectrumResult(*arrays, length, step)
    return front, {'gfda_inverse_bins': bins,
        'gfda_1_window_start_map': starts.reshape(shape),
        'gfda_1_window_end_map': np.where(starts >= 0, starts+length-1, -1).reshape(shape),
        'gfda_1_peak_frame_map': peaks.reshape(shape),
        'gfda_1_fit_point_count_map': points.reshape(shape)}
