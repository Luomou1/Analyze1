"""单轮重建与扫描坐标的数据结构。"""
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Clock:
    axis: FloatArray
    support: NDArray[np.bool_]
    gain: FloatArray
    offset: FloatArray
    frequency: FloatArray
    coefficients: FloatArray
    height: FloatArray
    source: NDArray[np.complex128]
    selected: NDArray[np.int64]
    tilt: FloatArray
    contrast: FloatArray
    diagnostics_json: str


@dataclass(frozen=True, slots=True)
class ReferenceProfiles:
    profiles: FloatArray
    y: FloatArray


@dataclass(frozen=True)
class Result:
    height_um: np.ndarray
    clock: Clock
    calibration: dict
    seconds: dict
