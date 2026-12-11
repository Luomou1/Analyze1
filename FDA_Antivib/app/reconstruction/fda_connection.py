"""Analysis.Core 的浮点 ConnectNoiseTolerant，独立于 EXE 整数连接。"""
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import label

from app.reconstruction.spectrum import FloatArray

HISTOGRAM_SIZE = 0x18000
BUCKET_COUNT = 30


@dataclass(frozen=True, slots=True)
class FdaConnection:
    connected: FloatArray
    merit: FloatArray
    labels: NDArray[np.int64]


def connection_merit(values: FloatArray, valid: NDArray[np.bool_], period: float) -> FloatArray:
    """0x213040：8邻域周期距离均值，少于三个有效邻点不连接。"""
    height, width = values.shape
    total = np.zeros(values.shape); count = np.zeros(values.shape, dtype=np.int64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == dx == 0:
                continue
            dst = (slice(max(0, -dy), min(height, height-dy)), slice(max(0, -dx), min(width, width-dx)))
            src = (slice(max(0, dy), min(height, height+dy)), slice(max(0, dx), min(width, width+dx)))
            good = valid[dst] & valid[src]
            delta = np.abs(values[dst]-values[src])
            distance = np.where(delta > period/2, np.abs(period-delta), delta)
            total[dst] += np.where(good, distance, 0.)
            count[dst] += good
    merit = np.full(values.shape, np.nan)
    np.divide(total, count, out=merit, where=valid & (count >= 3))
    return merit


def _no_turns(values: FloatArray, eligible: NDArray[np.bool_], period: float) -> NDArray[np.int64] | None:
    height, width = values.shape
    if height < 2 or width < 2:
        return np.full(values.shape, -1, dtype=np.int64)
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        dst = (slice(0, height-dy), slice(max(0, -dx), min(width, width-dx)))
        src = (slice(dy, height), slice(max(0, dx), min(width, width+dx)))
        if np.any(eligible[dst] & eligible[src] & (np.abs(values[dst]-values[src]) >= period/2)):
            return None
    regions, number = label(eligible, structure=np.ones((3, 3), dtype=bool))
    first = np.full(number+1, values.size, dtype=np.int64)
    # 初始种子从(0,0)开始，换行后x重置为1；最后一行/列不作种子。
    indices = np.arange(values.size).reshape(values.shape)
    np.minimum.at(first, regions[:-1, 1:-1].ravel(), indices[:-1, 1:-1].ravel())
    np.minimum.at(first, regions[0, :-1], indices[0, :-1])
    accepted = np.flatnonzero(first < values.size); accepted = accepted[accepted != 0]
    accepted = accepted[np.argsort(first[accepted])]
    mapping = np.full(number+1, -1, dtype=np.int64); mapping[accepted] = np.arange(len(accepted))
    return mapping[regions]


def connect_gap(values: FloatArray, valid: NDArray[np.bool_], period: float,
                threshold_percent: float = 10.) -> FdaConnection:
    """0x20C090/0x20D120/0x20D690：行优先内部种子、浮点质量分桶与桶内LIFO。"""
    merit = connection_merit(values, valid, period)
    cutoff = period*threshold_percent/100
    eligible = valid & (merit < cutoff)
    merit = np.where(eligible, merit, np.nan)
    labels = _no_turns(values, eligible, period)
    if labels is not None:
        return FdaConnection(np.where(labels >= 0, values, np.nan), merit, labels)
    quality = np.zeros(values.shape, dtype=np.int64)
    quality[eligible] = np.minimum(HISTOGRAM_SIZE-1, (merit[eligible]*HISTOGRAM_SIZE/cutoff).astype(np.int64))
    histogram = np.bincount(quality[eligible], minlength=HISTOGRAM_SIZE)
    target = max(1, int(eligible.sum())//BUCKET_COUNT)
    mapping = np.zeros(HISTOGRAM_SIZE, dtype=np.int64)
    bucket = accumulated = 0
    for i, count in enumerate(histogram):
        accumulated += int(count); mapping[i] = bucket
        if accumulated > target:
            bucket += 1; accumulated = 0
    buckets: list[list[tuple[int, int]]] = [[] for _ in range(bucket+1)]
    queued = np.zeros(values.shape, dtype=bool)
    orders = np.full(values.shape, np.nan)
    labels = np.full(values.shape, -1, dtype=np.int64)
    height, width = values.shape; region = 0
    for sy in range(height-1):
        for sx in range(0 if sy == 0 else 1, width-1):
            if not eligible[sy, sx] or queued[sy, sx]:
                continue
            orders[sy, sx] = 0.; labels[sy, sx] = region; queued[sy, sx] = True
            for yy in range(max(0, sy-1), min(height, sy+2)):
                for xx in range(max(0, sx-1), min(width, sx+2)):
                    if eligible[yy, xx] and not queued[yy, xx]:
                        buckets[mapping[quality[yy, xx]]].append((yy, xx)); queued[yy, xx] = True
            current = 0
            while current < len(buckets):
                if not buckets[current]:
                    current += 1; continue
                y, x = buckets[current].pop()
                candidates: list[tuple[float, float]] = []
                for yy in range(max(0, y-1), min(height, y+2)):
                    for xx in range(max(0, x-1), min(width, x+2)):
                        if not np.isfinite(orders[yy, xx]):
                            continue
                        delta = values[yy, xx]-values[y, x]
                        correction = 0 if abs(delta) < period/2 else (1 if delta > 0 else -1)
                        candidates.append((orders[yy, xx]+correction, merit[yy, xx]))
                # Core 默认连接保留冲突点，取最大邻点 merit 对应的级次；EXE 的拒绝分支不同。
                order = max(candidates, key=lambda item: item[1])[0]
                orders[y, x] = order; labels[y, x] = region
                for yy in range(max(0, y-1), min(height, y+2)):
                    for xx in range(max(0, x-1), min(width, x+2)):
                        if eligible[yy, xx] and not queued[yy, xx]:
                            next_bucket = int(mapping[quality[yy, xx]])
                            buckets[next_bucket].append((yy, xx)); current = min(current, next_bucket)
                            queued[yy, xx] = True
            region += 1
    return FdaConnection(np.where(labels >= 0, values+period*orders, np.nan), merit, labels)
