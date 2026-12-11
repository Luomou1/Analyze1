"""处理后平面的矩形范围和独立测量快照。"""
from dataclasses import dataclass
from math import ceil, floor

import numpy as np

from app.core.surface_options import SurfaceAnalysisError
from app.core.surface_processing import surface_stats

RegionBounds = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True, eq=False)
class PlaneRegion:
    """以对象身份关联列表和弹窗，避免数组值比较导致区域串号。"""

    bounds: RegionBounds
    data: np.ndarray
    sa: float
    sq: float
    pv: float
    valid_count: int
    valid_ratio: float


def rectangle_bounds(
    start: tuple[float, float], end: tuple[float, float], shape: tuple[int, int],
) -> RegionBounds:
    """选择落在矩形内的像素中心，返回 NumPy 左闭右开切片边界。"""
    if not all(np.isfinite((*start, *end))):
        raise SurfaceAnalysisError('矩形坐标必须是有限值。')
    x0, x1 = sorted((start[0], end[0]))
    y0, y1 = sorted((start[1], end[1]))
    rows, cols = shape
    # imshow 的像素中心在整数坐标；使用 ceil/floor 避免把框外像素算入区域。
    bounds = (max(0, ceil(x0)), max(0, ceil(y0)), min(cols, floor(x1) + 1), min(rows, floor(y1) + 1))
    left, top, right, bottom = bounds
    if right - left < 2 or bottom - top < 2:
        raise SurfaceAnalysisError('请框选至少 2×2 像素的区域，以显示二维和三维表面。')
    return bounds


def analyze_region(data: np.ndarray, bounds: RegionBounds) -> PlaneRegion:
    """保存完整裁剪数据；指标直接复用平面分析的零基准统计。"""
    left, top, right, bottom = bounds
    rows, cols = data.shape
    if not (0 <= left < right <= cols and 0 <= top < bottom <= rows):
        raise SurfaceAnalysisError('区域超出当前高度矩阵范围，请重新框选。')
    if right - left < 2 or bottom - top < 2:
        raise SurfaceAnalysisError('区域至少需要 2×2 像素。')
    snapshot = np.array(data[top:bottom, left:right], dtype=np.float64, copy=True)
    stats = surface_stats(snapshot)
    # 弹窗、二维图和三维图共享只读快照，后续框选不能改写已有区域。
    snapshot.setflags(write=False)
    return PlaneRegion(bounds, snapshot, stats['sa'], stats['sq'], stats['pv'],
                       int(stats['valid_count']), stats['valid_ratio'])
