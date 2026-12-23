"""正式扫描坐标的纳米展示与导出，不参与重建或修正扫描路线。"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Self

import numpy as np
from numpy.typing import NDArray

SCAN_COLUMNS: Final = ('Frame', 'Nominal_position_nm', 'Estimated_position_nm')
OBSERVATION_PADDING_FRAMES: Final = 10


class ScanTrajectoryError(ValueError):
    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class ScanTrajectory:
    nominal_nm: NDArray[np.float64]
    estimated_nm: NDArray[np.float64]

    @classmethod
    def from_positions(cls, nominal_um: NDArray[np.float64], estimated_um: NDArray[np.float64]) -> Self:
        """保留正式累计路线，每条路线各自起点归零，μm 转为 nm。"""
        nominal = np.asarray(nominal_um, dtype=np.float64)
        estimated = np.asarray(estimated_um, dtype=np.float64)
        if nominal.ndim != 1 or estimated.ndim != 1 or nominal.size != estimated.size or nominal.size < 2:
            raise ScanTrajectoryError('名义和估计扫描坐标必须是相同长度、至少两帧的一维数组。')
        if not np.isfinite(nominal).all() or not np.isfinite(estimated).all():
            raise ScanTrajectoryError('扫描坐标包含无效值，无法比较或导出。')
        nominal_nm = (nominal - nominal[0]) * 1000.0
        estimated_nm = (estimated - estimated[0]) * 1000.0
        nominal_nm.setflags(write=False)
        estimated_nm.setflags(write=False)
        return cls(nominal_nm, estimated_nm)

    @property
    def nominal_steps_nm(self) -> NDArray[np.float64]:
        return np.concatenate(([np.nan], np.diff(self.nominal_nm)))

    @property
    def estimated_steps_nm(self) -> NDArray[np.float64]:
        return np.concatenate(([np.nan], np.diff(self.estimated_nm)))

    def observed_step_slice(self, confidence: NDArray[np.float64]) -> slice:
        """返回帧间步长的切片；步长标在当前帧，首个间隔对应第2帧。"""
        observed = self._observed_indices(confidence)
        return slice(max(0, int(observed[0])-OBSERVATION_PADDING_FRAMES),
                     min(self.nominal_nm.size-1, int(observed[-1])+OBSERVATION_PADDING_FRAMES+1))

    def observed_position_slice(self, confidence: NDArray[np.float64]) -> slice:
        """累计路线保留观测区间前后10帧，允许显示记录的第1帧。"""
        observed = self._observed_indices(confidence)
        return slice(max(0, int(observed[0])+1-OBSERVATION_PADDING_FRAMES),
                     min(self.nominal_nm.size, int(observed[-1])+OBSERVATION_PADDING_FRAMES+2))

    def estimated_segments(self, confidence: NDArray[np.float64]) -> tuple[slice, ...]:
        """每个受支持的步长连接两帧。连续区间各自保留首尾端点，不补名义帧。"""
        steps = self._observed_indices(confidence)
        valid = np.isfinite(self.estimated_nm)
        steps = steps[valid[steps] & valid[steps + 1]]
        if not steps.size:
            raise ScanTrajectoryError('没有两端均有估计位置的观测步长。')
        runs = np.split(steps, np.flatnonzero(np.diff(steps) > 1) + 1)
        return tuple(slice(int(run[0]), int(run[-1]) + 2) for run in runs)

    def _observed_indices(self, confidence: NDArray[np.float64]) -> NDArray[np.int64]:
        values = np.asarray(confidence, dtype=float)
        interval_count = self.nominal_nm.size-1
        if values.ndim != 1 or values.size != interval_count or not np.isfinite(values).all():
            raise ScanTrajectoryError('观测置信度必须与帧间步长数量一致且全部有限。')
        observed = np.flatnonzero(values > 0)
        if not observed.size:
            raise ScanTrajectoryError('没有由图像估计的观测步长。')
        return observed


def export_scan_trajectory(path: Path, trajectory: ScanTrajectory, selected: slice) -> None:
    """仅保存选定范围的原始帧号和累计位置，保留扫描起点基准。"""
    delimiter = ',' if path.suffix.lower() == '.csv' else '\t'
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, delimiter=delimiter)
        writer.writerow(SCAN_COLUMNS)
        frames = np.arange(1, trajectory.nominal_nm.size+1)[selected]
        rows = zip(trajectory.nominal_nm[selected], trajectory.estimated_nm[selected], strict=True)
        for frame, row in zip(frames, rows, strict=True):
            writer.writerow([str(frame), *(format(float(value), '.17g') for value in row)])
