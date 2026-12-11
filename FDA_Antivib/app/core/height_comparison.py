"""两组高度数据按共同像素坐标取样，不改变高度基准或填补无效点。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

from app.core.surface_analysis import load_height_matrix

HeightMatrix: TypeAlias = NDArray[np.float64]
PixelPoint: TypeAlias = tuple[int, int]


class ComparisonError(ValueError):
    """可向用户直接展示的数据或轮廓选择错误。"""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class ComparisonData:
    first: HeightMatrix
    second: HeightMatrix
    names: tuple[str, str]
    height_limits: tuple[float, float] = field(init=False)
    common_shape: tuple[int, int] = field(init=False)

    def __post_init__(self) -> None:
        bounds: list[tuple[float, float]] = []
        for name, matrix in (('first', self.first), ('second', self.second)):
            values = np.array(matrix, dtype=np.float64, copy=True)
            if values.ndim != 2 or min(values.shape) < 2:
                raise ComparisonError('高度数据必须是至少 2×2 的二维矩阵。')
            if np.isinf(values).any():
                raise ComparisonError('高度数据包含无穷值，请检查源文件与换算系数。')
            finite = values[np.isfinite(values)]
            if not finite.size:
                raise ComparisonError('高度数据没有有效点，请检查源文件。')
            bounds.append((float(finite.min()), float(finite.max())))
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        lower = min(bound[0] for bound in bounds)
        upper = max(bound[1] for bound in bounds)
        object.__setattr__(self, 'height_limits', (lower, upper) if lower < upper else (lower - 0.5, upper + 0.5))
        object.__setattr__(self, 'common_shape', (
            min(self.first.shape[0], self.second.shape[0]),
            min(self.first.shape[1], self.second.shape[1]),
        ))


@dataclass(frozen=True, slots=True)
class ProfilePath:
    """两端均包含的直线轮廓，坐标按零起点 (X, Y) 表示。"""

    start: PixelPoint
    end: PixelPoint


@dataclass(frozen=True, slots=True)
class ProfileComparison:
    distance: HeightMatrix
    first: HeightMatrix
    second: HeightMatrix

    @property
    def delta(self) -> HeightMatrix:
        return self.second - self.first

    @property
    def valid_count(self) -> int:
        return int(np.isfinite(self.delta).sum())

    @property
    def mean_delta(self) -> float:
        delta = self.delta
        finite = delta[np.isfinite(delta)]
        return float(finite.mean()) if finite.size else float('nan')

    @property
    def rmse(self) -> float:
        delta = self.delta
        finite = delta[np.isfinite(delta)]
        return float(np.sqrt(np.mean(finite ** 2))) if finite.size else float('nan')


def profile_coordinates(profile: ProfileComparison, path: ProfilePath) -> tuple[HeightMatrix, str]:
    """行取 X、列取 Y；斜线取跨度较大的轴，显示与导出使用同一像素坐标。"""
    use_y = abs(path.end[1] - path.start[1]) > abs(path.end[0] - path.start[0])
    axis = 1 if use_y else 0
    coordinates = np.linspace(path.start[axis] + 1, path.end[axis] + 1, profile.distance.size)
    return coordinates, 'Y' if use_y else 'X'


def load_comparison(paths: tuple[Path, Path], factors: tuple[float, float]) -> ComparisonData:
    matrices: list[HeightMatrix] = []
    for label, path, factor in zip(('A', 'B'), paths, factors, strict=True):
        try:
            matrix = load_height_matrix(path, factor)
            if not np.isfinite(matrix).any() or np.isinf(matrix).any():
                raise ComparisonError('文件没有有效高度，或换算后包含无穷值。')
        except (OSError, ValueError) as error:
            raise ComparisonError(f'数据 {label}：{error}') from error
        matrices.append(matrix)
    return ComparisonData(matrices[0], matrices[1], (paths[0].name, paths[1].name))


def compare_profiles(data: ComparisonData, path: ProfilePath) -> ProfileComparison:
    rows, cols = data.common_shape
    for x, y in (path.start, path.end):
        if not (0 <= x < cols and 0 <= y < rows):
            raise ComparisonError('轮廓端点必须位于两组数据的共同区域内。')
    length = float(np.hypot(path.end[0] - path.start[0], path.end[1] - path.start[1]))
    if length == 0:
        raise ComparisonError('请选择两个不同的点，轮廓两点不能重合。')
    count = int(np.ceil(length)) + 1
    x_coords = np.linspace(path.start[0], path.end[0], count)
    y_coords = np.linspace(path.start[1], path.end[1], count)
    profiles: list[HeightMatrix] = []
    for matrix in (data.first, data.second):
        # 双线性插值只接受全部有效的参与点；零权重的 NaN 邻点不污染整数像素。
        # 先裁出轮廓包围盒，避免每次移动选线都扫描整张大矩阵。
        left, top = int(x_coords.min()), int(y_coords.min())
        right, bottom = int(x_coords.max()) + 1, int(y_coords.max()) + 1
        region = matrix[top:bottom, left:right]
        coordinates = np.array([y_coords - top, x_coords - left])
        valid = np.isfinite(region)
        weights = map_coordinates(valid.astype(float), coordinates, order=1, prefilter=False)
        sampled = map_coordinates(np.where(valid, region, 0.0), coordinates, order=1, prefilter=False)
        sampled[weights < 1.0 - 1e-12] = np.nan
        profiles.append(sampled)
    return ProfileComparison(np.linspace(0.0, length, count), profiles[0], profiles[1])
