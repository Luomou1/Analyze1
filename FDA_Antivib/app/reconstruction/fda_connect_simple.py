"""Core模式4的相位区域连接；与模式2的差值区域独立。"""
import numpy as np

from app.reconstruction.fda_config import FdaConfig
from app.reconstruction.fda_connection import FdaConnection, connect_gap
from app.reconstruction.spectrum import FloatArray
from numpy.typing import NDArray


def connect_phase(values: FloatArray, valid: NDArray[np.bool_], period: float,
                  config: FdaConfig) -> FdaConnection:
    if config.connection_type == 0:
        result = connect_gap(values, valid, period, config.phase_threshold_percent)
    else:
        result = _simple(values, valid, period)
    accepted = result.labels >= 0
    if not accepted.any():
        return result
    sizes = np.bincount(result.labels[accepted])
    keep = (sizes >= config.minimum_region_size) & (sizes <= config.maximum_region_size)
    retained = accepted.copy(); retained[accepted] &= keep[result.labels[accepted]]
    connected = np.where(retained, result.connected, np.nan)
    labels = np.where(retained, result.labels, -1)
    if config.connection_type == 0:
        from app.reconstruction.fda_region_alignment import align_regions
        connected = align_regions(connected, labels, period)
    return FdaConnection(connected, result.merit, labels)


def _simple(values: FloatArray, valid: NDArray[np.bool_], period: float) -> FdaConnection:
    height, width = values.shape
    labels = np.full(values.shape, -1, dtype=np.int64)
    connected = np.full(values.shape, np.nan)
    region = 0
    for sy in range(height):
        for sx in range(width):
            if not valid[sy, sx] or labels[sy, sx] >= 0:
                continue
            stack = [(sy, sx)]; labels[sy, sx] = region; connected[sy, sx] = values[sy, sx]
            while stack:
                y, x = stack.pop()
                for yy, xx in ((y-1, x-1), (y-1, x), (y-1, x+1), (y, x-1),
                               (y, x+1), (y+1, x-1), (y+1, x), (y+1, x+1)):
                    if not 0 <= yy < height or not 0 <= xx < width or not valid[yy, xx]:
                        continue
                    delta = values[yy, xx]-connected[y, x]
                    turns = np.ceil((delta-period/2)/period) if delta > period/2 else np.floor((delta+period/2)/period) if delta < -period/2 else 0.
                    candidate = values[yy, xx]-turns*period
                    if labels[yy, xx] < 0:
                        labels[yy, xx] = region; connected[yy, xx] = candidate; stack.append((yy, xx))
            region += 1
    return FdaConnection(connected, np.full(values.shape, np.nan), labels)
