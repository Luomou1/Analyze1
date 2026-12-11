"""使用正式GFDA参考快照重现空间高度—强度映射，不修改扫描运动。"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.gfda_phase import GfdaError, MAX_CONDITION, MIN_PIXELS, model_basis
from app.reconstruction.gfda_scan import MAX_REFERENCE_PIXELS, REFERENCE_PHASE_HALF_WIDTH
from app.reconstruction.spectrum import FloatArray

class PairSnapshot(TypedDict):
    gfda_selection_height_um: FloatArray
    gfda_initial_height_um: FloatArray
    gfda_nominal_step_um: float
    gfda_scan_k0: float
    gfda_reference_range: NDArray[np.int64]
    scan_positions_raw_um: FloatArray
    scan_step_confidence: FloatArray
    scan_phase_estimated_rad: FloatArray


@dataclass(frozen=True, slots=True)
class HeightIntensityPair:
    first_frame: int
    pixels: NDArray[np.int64]
    height_um: FloatArray
    selection_um: FloatArray
    phase_coordinate: FloatArray
    background: FloatArray
    raw: FloatArray
    normalized: FloatArray
    fitted: FloatArray
    coefficients: FloatArray
    carrier: float
    group_center_um: float
    observed_step_nm: float

    def curve(self, heights_um: FloatArray) -> FloatArray:
        """横坐标与界面散点相同，使用初始细高度。"""
        center = (self.height_um.min()+self.height_um.max())/2
        return model_basis(2*self.carrier*(heights_um-center))@self.coefficients


@dataclass(frozen=True, slots=True)
class HeightIntensitySource:
    pixels: NDArray[np.int64]
    selection_um: FloatArray
    phase_um: FloatArray
    signals: FloatArray
    background: FloatArray
    step_um: float
    carrier: float
    start_um: float
    reference_range: tuple[int, int]
    confidence: FloatArray
    phase_steps: FloatArray

    @classmethod
    def from_result(cls, cube: FloatArray, result: PairSnapshot) -> HeightIntensitySource:
        """候选池抽取顺序、背景中位数与正式运动估计一致。"""
        selection = np.asarray(result['gfda_selection_height_um'], dtype=float)
        phase = np.asarray(result['gfda_initial_height_um'], dtype=float)
        if cube.ndim != 3 or selection.shape != cube.shape[:2] or phase.shape != selection.shape:
            raise GfdaError('原始图像与本次参考高度尺寸不一致。')
        confidence = np.asarray(result['scan_step_confidence'], dtype=float).copy()
        phase_steps = np.asarray(result['scan_phase_estimated_rad'], dtype=float).copy()
        if confidence.shape != (cube.shape[-1]-1,) or phase_steps.shape != confidence.shape:
            raise GfdaError('原始图像与本次帧间运动数量不一致。')
        indices = np.flatnonzero(np.isfinite(selection.ravel()) & np.isfinite(phase.ravel()))
        indices = indices[::max(1, int(np.ceil(indices.size/MAX_REFERENCE_PIXELS)))]
        if indices.size < MIN_PIXELS:
            raise GfdaError('本次结果没有足够的初始参考像素。')
        pixels = np.column_stack((indices % cube.shape[1], indices // cube.shape[1]))
        selected = selection.ravel()[indices]
        phases = phase.ravel()[indices]
        signals = cube.reshape(-1, cube.shape[-1])[indices].astype(float)
        background = np.median(signals, axis=1)
        for array in (pixels, selected, phases, signals, background, confidence, phase_steps):
            array.setflags(write=False)
        bounds = result['gfda_reference_range']
        return cls(pixels, selected, phases, signals, background,
            float(result['gfda_nominal_step_um']), float(result['gfda_scan_k0']),
            float(result['scan_positions_raw_um'][0]), (int(bounds[0]), int(bounds[1])),
            confidence, phase_steps)

    def pair(self, first_frame: int) -> HeightIntensityPair:
        """选择1-based相邻帧对；外侧参考组钳制在中央可靠区边缘。"""
        frame = first_frame-1
        if not 0 <= frame < self.signals.shape[1]-1:
            raise GfdaError('请选择真实记录内的一对相邻帧。')
        relative_group = (np.clip(frame, *self.reference_range)+.5)*self.step_um
        group = self.start_um+relative_group
        # 与正式估计保持相同减法顺序，非零扫描起点时也不改变边界选点。
        offset = ((self.selection_um-self.start_um)-relative_group)*2*self.carrier
        raw = self.signals[:, frame:frame+2]
        selected = ((np.abs(offset) <= REFERENCE_PHASE_HALF_WIDTH) & np.isfinite(self.background)
                    & (self.background > 0) & np.isfinite(raw).all(axis=1))
        if selected.sum() < MIN_PIXELS:
            raise GfdaError('所选帧对没有足够的参考像素。')
        # 相位坐标沿用初始细高度，不能用去趋势后的选点高度替代。
        q = ((self.phase_um[selected]-self.start_um)-relative_group)*2*self.carrier
        q -= (q.min()+q.max())/2
        normalized = raw[selected]/self.background[selected, None]-1
        design = model_basis(q)
        coefficients, _, rank, singular = np.linalg.lstsq(design, normalized, rcond=None)
        if rank < design.shape[1] or singular[-1] <= singular[0]/MAX_CONDITION:
            raise GfdaError('所选参考像素的七参数拟合秩亏或病态。')
        observed_step = (self.phase_steps[frame]/(2*self.carrier)*1000
                         if self.confidence[frame] > 0 else np.nan)
        return HeightIntensityPair(first_frame, self.pixels[selected], self.phase_um[selected],
            self.selection_um[selected], q, self.background[selected], raw[selected], normalized,
            design@coefficients, coefficients, self.carrier, float(group), float(observed_step))


def export_height_intensity(path: Path, pair: HeightIntensityPair) -> None:
    """仅导出Origin绘图所需的一列X和四列Y，与界面数值一致。"""
    values = np.column_stack((pair.height_um*1000, pair.normalized, pair.fitted))
    delimiter = ',' if path.suffix.lower() == '.csv' else '\t'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter=delimiter)
        writer.writerow(('Height_nm', f'Intensity_frame_{pair.first_frame}',
            f'Intensity_frame_{pair.first_frame+1}', f'Fit_frame_{pair.first_frame}',
            f'Fit_frame_{pair.first_frame+1}'))
        for row in values[np.argsort(pair.height_um, kind='stable')]:
            writer.writerow([format(float(value), '.17g') if np.isfinite(value) else '' for value in row])
