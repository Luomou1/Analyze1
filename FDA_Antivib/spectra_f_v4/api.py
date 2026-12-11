"""SPECTRA-F V4 单轮重建。长度单位为 µm。"""
from time import perf_counter

import numpy as np

from .model import Result
from .direct_height import full_height
from .predictive_order import review
from .spectral_clock import fit_clock


def reconstruct(cube, step_um, *, workers=4, axis_model='count_selected', progress=None):
    """从本轮 H×W×N 强度及名义步长重建每个原生像素，返回高度和该轮时钟。"""
    cube = np.asarray(cube)
    if (cube.ndim != 3 or cube.shape[0] < 32 or cube.shape[1] < 2 or cube.shape[-1] < 24
            or not np.issubdtype(cube.dtype, np.number)
            or np.iscomplexobj(cube)
            or not np.isfinite(step_um) or step_um <= 0 or not isinstance(workers, int) or workers < 1):
        raise ValueError('需要原生 H×W×N 图像、有限正步长和正整数线程数')
    if axis_model != 'count_selected':
        raise ValueError('V4 从本轮原始计数选择扫描轨迹')
    start = perf_counter()
    clock, logs = fit_clock(cube, step_um, workers=workers)
    if progress:
        progress(45)
    front = perf_counter()
    height, logs['height_fit'] = full_height(cube, step_um, clock, workers=workers)
    if progress:
        progress(93)
    height, logs['final_order_review'] = review(cube, clock, step_um, height)
    end = perf_counter()
    logs['finite_pixels'] = int(np.isfinite(height).sum())
    if progress:
        progress(100)
    return Result(height, clock, logs, dict(frontend=front-start, backend=end-front))
