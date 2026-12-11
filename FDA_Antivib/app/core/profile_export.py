"""导出 Origin 可直接按列读取的轮廓文本。"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Final

import numpy as np

from app.core.height_comparison import ProfileComparison, ProfilePath, profile_coordinates

PROFILE_COLUMNS: Final = ('Distance_px', 'Height_A_nm', 'Height_B_nm', 'Delta_B_minus_A_nm')


def export_comparison_profile(path: Path, profile: ProfileComparison, sample_path: ProfilePath | None = None) -> None:
    """有选线时导出图中实际 X/Y 坐标；仅给采样数据时导出沿线距离。"""
    delimiter = ',' if path.suffix.lower() == '.csv' else '\t'
    coordinates, columns = profile.distance, PROFILE_COLUMNS
    if sample_path is not None:
        coordinates, axis = profile_coordinates(profile, sample_path)
        columns = (f'{axis}_pixels', *PROFILE_COLUMNS[1:])
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter=delimiter)
        writer.writerow(columns)
        for row in zip(coordinates, profile.first, profile.second, profile.delta, strict=True):
            writer.writerow(format(float(value), '.17g') if np.isfinite(value) else '' for value in row)
