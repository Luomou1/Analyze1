"""三区台阶测高：A、B 联合确定基准，C 相对基准计算带符号高度。"""
from dataclasses import dataclass, replace
from typing import TypeAlias

import numpy as np

from app.core.surface_analysis import StepAnalysisResult, _layer_statistics
from app.core.surface_options import SurfaceAnalysisError
from app.core.surface_processing import height_matrix
from app.core.surface_segmentation import _segment_step
from app.core.surface_step_report import RegionStatistics, _region_stats


RegionBounds: TypeAlias = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class ThreeRegionMeasurement:
    reference_a: RegionBounds
    reference_b: RegionBounds
    measurement_region: RegionBounds
    step_height: float
    coefficients: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class ThreeRegionReport:
    measurement: ThreeRegionMeasurement
    region_a: RegionStatistics
    region_b: RegionStatistics
    region_c: RegionStatistics
    reference: str = 'joint_reference_plane'


def _region_masks(regions: tuple[RegionBounds, ...], shape: tuple[int, int]) -> tuple[np.ndarray, ...]:
    """限定在图像内且禁止区域重叠，避免测量点混入参考拟合。"""
    if len(regions) != 3:
        raise SurfaceAnalysisError('三区方法需要三个区域：参考区 A、参考区 B、测量区 C。')
    masks: list[np.ndarray] = []
    rows, cols = shape
    for left, top, right, bottom in regions:
        if not (0 <= left < right <= cols and 0 <= top < bottom <= rows):
            raise SurfaceAnalysisError('区域超出有效图像范围，请重新框选。')
        mask = np.zeros(shape, dtype=bool)
        mask[top:bottom, left:right] = True
        if any(np.any(mask & previous) for previous in masks):
            raise SurfaceAnalysisError('三区不能重叠，请分别框选同层参考区 A、B 和测量区 C。')
        masks.append(mask)
    return tuple(masks)


def evaluate_three_regions(
    source: StepAnalysisResult, regions: tuple[RegionBounds, ...],
) -> tuple[StepAnalysisResult, ThreeRegionReport]:
    """返回共同参考面校正后的高度、分层结果及三区统计；输入结果不变。"""
    matrix = height_matrix(source.processed)
    masks = _region_masks(regions, matrix.shape)
    # 补洞值可以用于显示，但不能用于建立基准或参与三区测高。
    valid = np.isfinite(matrix) & np.isfinite(source.original)
    for name, mask in zip(('A', 'B', 'C'), masks, strict=True):
        if not np.any(mask & valid):
            raise SurfaceAnalysisError(f'区域 {name} 没有有效实测点，请重新框选。')
    reference_mask = (masks[0] | masks[1]) & valid
    y, x = np.nonzero(reference_mask)
    center_x, center_y = float(np.mean(x)), float(np.mean(y))
    design = np.column_stack((x-center_x, y-center_y, np.ones(x.size)))
    coefficients, _, rank, _ = np.linalg.lstsq(design, matrix[reference_mask], rcond=None)
    if rank < 3:
        raise SurfaceAnalysisError('参考区 A、B 至少需要三个不共线的有效实测点。')
    a, b, center_height = (float(value) for value in coefficients)
    c = center_height-a*center_x-b*center_y
    yy, xx = np.indices(matrix.shape, dtype=float)
    # 中心化坐标拟合和扣除，降低大图像坐标与高度偏置导致的数值损失。
    fitted = a*(xx-center_x) + b*(yy-center_y) + center_height
    corrected = matrix-fitted
    measured = np.where(valid, corrected, np.nan)
    height = float(np.mean(measured[masks[2] & valid]))
    measurement = ThreeRegionMeasurement(regions[0], regions[1], regions[2], height, (a, b, c))
    report = ThreeRegionReport(measurement,
        _region_stats(measured, regions[0], 'mean'),
        _region_stats(measured, regions[1], 'mean'),
        _region_stats(measured, regions[2], 'mean'))
    cluster_map, threshold = _segment_step(corrected)
    result = replace(source, leveled=corrected, processed=corrected,
        fitted_surface=fitted, coefficients=np.array((a, b, c)), cluster_map=cluster_map,
        threshold=threshold, layer_stats=_layer_statistics(corrected, cluster_map))
    return result, report
