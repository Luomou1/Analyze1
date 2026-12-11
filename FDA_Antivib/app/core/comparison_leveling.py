"""对两组完整高度矩阵独立调平，复用平面与三区参考面算法。"""
from enum import StrEnum
from typing import TypeAlias, assert_never

import numpy as np

from app.core.height_comparison import ComparisonData, ComparisonError, HeightMatrix
from app.core.surface_analysis import analyze_step
from app.core.surface_operators import remove_form
from app.core.surface_options import SurfaceOptions
from app.core.surface_three_regions import RegionBounds, evaluate_three_regions


class LevelingMethod(StrEnum):
    PLANE = '平面（plane）'
    THREE_REGIONS = '三区调平'


RegionSelection: TypeAlias = tuple[RegionBounds, ...]
RegionPair: TypeAlias = tuple[RegionSelection, RegionSelection]


def level_comparison(
    source: ComparisonData, method: LevelingMethod, regions: RegionPair | None = None,
) -> ComparisonData:
    """不叠加滤波、去尖峰或补洞；两组均成功才返回新的对比数据。"""
    corrected: list[HeightMatrix] = []
    for index, (letter, matrix) in enumerate(zip(('A', 'B'), (source.first, source.second), strict=True)):
        try:
            match method:
                case LevelingMethod.PLANE:
                    result, _, _ = remove_form(matrix, 'Plane')
                case LevelingMethod.THREE_REGIONS:
                    if regions is None:
                        raise ComparisonError('请分别为两组数据选择三个区域。')
                    # SurfaceOptions 默认去尖峰；对比调平必须显式关闭，保留实测有效域。
                    step = analyze_step(matrix, options=SurfaceOptions(remove='Three Regions', remove_spikes=False))
                    leveled, _ = evaluate_three_regions(step, regions[index])
                    result = leveled.processed
                case unreachable:
                    assert_never(unreachable)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise ComparisonError(f'数据 {letter}：{error}') from error
        corrected.append(result)
    return ComparisonData(corrected[0], corrected[1], source.names)
