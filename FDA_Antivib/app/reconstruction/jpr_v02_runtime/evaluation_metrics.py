"""冻结评价定义的边界修正；独立于重建源码摘要，不修改既有批量物理计算。"""
from __future__ import annotations

import numpy as np

from lg_metrics import measure as frozen_measure


def measure(height: np.ndarray, common: np.ndarray, stride: int,
            edges: tuple[float, float] | None = None, margin: int = 64) -> dict:
    yy, xx = np.indices(height.shape, dtype=float)
    xx, yy = xx*stride, yy*stride
    keep = common & np.isfinite(height)
    if edges:
        keep &= ((xx >= 32) & (xx < 1248) & (yy >= 32) & (yy < 992)
                 & (abs(xx-edges[0]) >= margin) & (abs(xx-edges[1]) >= margin))
    count = int(keep.sum())
    if count < 8:
        return {'status': 'insufficient_common_mask', 'pixels': count}
    design = [np.ones(count), xx[keep], yy[keep]]
    if edges:
        high = (xx[keep] > edges[0]) & (xx[keep] < edges[1])
        if not high.any() or high.all():
            return {'status': 'insufficient_platform_support', 'pixels': count,
                    'central_pixels': int(high.sum()), 'outer_pixels': int((~high).sum())}
        design.append(high.astype(float))
    matrix = np.column_stack(design)
    if np.linalg.matrix_rank(matrix) != matrix.shape[1]:
        return {'status': 'rank_deficient_evaluation_design', 'pixels': count}
    left = xx[keep] < edges[0] if edges else None
    right = xx[keep] > edges[1] if edges else None
    if not edges or (left.any() and right.any()):
        result = frozen_measure(height, common, stride, edges, margin)
        if edges:
            result['outer_platform_status'] = 'ok'
        return result
    # 任务H仍有支持，但左右外台面一致性不可测；不用空数组均值制造NaN。
    coefficient = np.linalg.lstsq(matrix, height[keep], rcond=None)[0]
    residual = (height[keep]-matrix @ coefficient)*1000
    leveled = height[keep]-matrix[:, :3] @ coefficient[:3]
    difference = float((leveled[high].mean()-leveled[~high].mean())*1000)
    return {'status': 'ok', 'pixels': count, 'sa_nm': float(np.mean(abs(residual))),
            'sq_nm': float(np.sqrt(np.mean(residual**2))), 'coverage': float(np.isfinite(height).mean()),
            'plane_x_nm_per_px': float(coefficient[1]*1000), 'plane_y_nm_per_px': float(coefficient[2]*1000),
            'step_signed_nm': difference, 'step_mean_nm': abs(difference), 'reference_error_nm': None,
            'certificate_status': 'unavailable', 'outer_platform_difference_nm': None,
            'outer_platform_status': 'missing_outer_platform'}
