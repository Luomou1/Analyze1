"""把单轮 SF-V4 的原生高度和扫描坐标映射为桌面程序的结果。"""
from threading import Lock

import numpy as np

_blas_scope = Lock()


def analyze_sfv4(cube, step_um, start_um, maximum, progress=None):
    from numba import get_num_threads, set_num_threads
    from spectra_f_v4.api import reconstruct
    from threadpoolctl import threadpool_limits

    if maximum != 4095:
        raise ValueError('SF-V4 需要解码到 0–4095 的 Mono12 单轮计数。')
    data = np.asarray(cube)
    if data.ndim != 3 or not data.size or not np.isfinite(start_um):
        raise ValueError('SF-V4 需要单轮行 × 列 × 帧数据和有限的扫描起点。')
    low, high = np.min(data), np.max(data)
    if not (0 <= low <= high <= 4095):
        raise ValueError('SF-V4 输入超出 0–4095，或包含非有限计数。')
    if progress:
        progress(2)
    # 逐块并行由数值内核负责。调用线程内的留帧拟合不再嵌套启动一组线程。
    original_threads = get_num_threads()
    try:
        set_num_threads(1)
        # BLAS 线程数是进程级状态，并发调用不能交错恢复该设置。
        with _blas_scope, threadpool_limits(limits=1, user_api='blas'):
            result = reconstruct(data, step_um, progress=progress)
    finally:
        set_num_threads(original_threads)
    clock = result.clock
    nominal = start_um + np.arange(data.shape[-1]) * step_um
    position = start_um + clock.axis
    height = (start_um + result.height_um) * 1000.0
    unavailable = np.broadcast_to(np.float32(np.nan), height.shape)
    return dict(
        analysis_method='sfv4', h_prime=height, heightMap_prime=height,
        h=unavailable, heightMap=unavailable, phi0=unavailable, phi0_map=unavailable,
        k0_value=np.nan, k0_index=-1, height_role='SF-V4 原生高度',
        scan_positions_raw_um=nominal, scan_positions_used_um=position,
        scan_step_used_um=np.diff(position), scan_position_correction_um=clock.axis-(nominal-start_um),
        sfv4_support=clock.support, sfv4_tilt_um=clock.tilt, sfv4_frequency_rad_um=clock.frequency,
        sfv4_source=clock.source, sfv4_calibration=result.calibration, sfv4_seconds=result.seconds,
        nominal_step_um=step_um, frame_count=data.shape[-1],
    )
