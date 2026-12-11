"""冻结的评价器；高度以µm输入，报告nm，不参与重建。"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from lg_io import FloatArray, Json


def measure(height: FloatArray, common: NDArray[np.bool_], stride: int,
            edges: tuple[float, float] | None = None, margin: int = 64) -> dict[str, Json]:
    yy, xx = np.indices(height.shape, dtype=float)
    xx *= stride
    yy *= stride
    keep = common & np.isfinite(height)
    if edges:
        left, right = edges
        keep &= ((xx >= 32) & (xx < 1248) & (yy >= 32) & (yy < 992)
                 & (abs(xx-left) >= margin) & (abs(xx-right) >= margin))
    count = int(keep.sum())
    if count < 8:
        return {'status': 'insufficient_common_mask', 'pixels': count}
    design = [np.ones(count), xx[keep], yy[keep]]
    if edges:
        design.append(((xx[keep] > edges[0]) & (xx[keep] < edges[1])).astype(float))
    matrix = np.column_stack(design)
    coefficient = np.linalg.lstsq(matrix, height[keep], rcond=None)[0]
    residual = (height[keep] - matrix @ coefficient) * 1000
    result: dict[str, Json] = {'status': 'ok', 'pixels': count,
        'sa_nm': float(np.mean(abs(residual))), 'sq_nm': float(np.sqrt(np.mean(residual**2))),
        'coverage': float(np.isfinite(height).mean()), 'plane_x_nm_per_px': float(coefficient[1]*1000),
        'plane_y_nm_per_px': float(coefficient[2]*1000)}
    if edges:
        # 共同倾斜回归后平台的算术均值差，系数H与此量代数等价。
        leveled = height[keep] - matrix[:, :3] @ coefficient[:3]
        high = matrix[:, 3] > .5
        result['step_signed_nm'] = float((leveled[high].mean()-leveled[~high].mean())*1000)
        result['step_mean_nm'] = abs(result['step_signed_nm'])
        result['reference_error_nm'] = None
        result['certificate_status'] = 'unavailable'
        outer_left = xx[keep] < edges[0]
        outer_right = xx[keep] > edges[1]
        result['outer_platform_difference_nm'] = float((leveled[outer_left].mean()-leveled[outer_right].mean())*1000)
    return result


def locate_edges(gfda_height: FloatArray, stride: int) -> tuple[float, float]:
    derivative = np.nanmedian(np.diff(gfda_height, axis=1), axis=0)
    return tuple(sorted([(float(np.nanargmax(derivative))+.5)*stride,
                         (float(np.nanargmin(derivative))+.5)*stride]))
