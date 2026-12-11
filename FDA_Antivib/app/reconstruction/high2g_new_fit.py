"""Metro相位拟合：检测连续带，实际使用左边界起的最多8点。"""
from typing import Final, TypeAlias
import numpy as np
from numpy.typing import NDArray
from app.reconstruction.spectrum import FloatArray

MAXIMUM_FIT_POINTS: Final = 8

MetroPhaseFit: TypeAlias = tuple[
    FloatArray, FloatArray, FloatArray, NDArray[np.bool_], NDArray[np.int64],
    NDArray[np.int64], NDArray[np.float32], NDArray[np.float32],
]


def fit_metro_phase(spectra: NDArray[np.complex128], bins: NDArray[np.int64],
                    threshold: float, length: int) -> MetroPhaseFit:
    power = (spectra.real**2+spectra.imag**2).astype(np.float32)
    if length % 2 == 0:
        sign = (-1.)**bins
        phase = np.arctan2(spectra.imag*sign, spectra.real*sign).astype(np.float32)
    else:
        # 奇数N的中心是真实floor(N/2)样点，不能套用偶数N的(-1)^bin。
        phase = np.angle(spectra*np.exp(-2j*np.pi*bins*(length//2)/length)).astype(np.float32)
    good = np.isfinite(power) & (power > np.float32(threshold))
    row = np.arange(len(power))
    peak = np.argmax(np.where(good, power, 0.), axis=1)
    valid = good[row, peak] & (peak > 0) & (peak < len(bins)-1)
    left, right = peak.copy(), peak.copy()
    for direction, edge in ((-1, left), (1, right)):
        alive = valid.copy()
        for distance in range(1, len(bins)):
            col = peak+direction*distance
            alive &= (col >= 0) & (col < len(bins))
            rows = row[alive]
            alive[rows[~good[rows, col[rows]]]] = False
            rows = row[alive]
            edge[rows] = col[rows]
    valid &= right-left+1 >= 3
    # 保留检测右边界用于诊断；实际拟合区间与Metro完全一致，不改成主峰居中。
    used_right = np.minimum(right, left+MAXIMUM_FIT_POINTS-1)
    expanded = np.full_like(phase, np.nan)
    for j in range(len(bins)):
        selected = valid & (left <= j) & (used_right >= j)
        starts = selected & (left == j)
        expanded[starts, j] = phase[starts, j]
        if j:
            selected &= left < j
            difference = phase[selected, j]-expanded[selected, j-1]
            expanded[selected, j] = phase[selected, j]+np.where(difference > np.pi, -2*np.pi,
                np.where(difference < -np.pi, 2*np.pi, 0))
    weights = np.where(np.isfinite(expanded), power, 0.)
    x = (bins[None, :]-bins[left, None]).astype(np.float32)
    y = np.nan_to_num(expanded, nan=0.)
    s0 = weights.sum(1); s1 = (weights*x).sum(1); s2 = (weights*x*x).sum(1)
    t0 = (weights*y).sum(1); t1 = (weights*x*y).sum(1)
    determinant = s0*s2-s1*s1
    valid &= determinant > 0
    slope = np.full(len(row), np.nan, dtype=np.float32)
    local = slope.copy()
    np.divide(s0*t1-s1*t0, determinant, out=slope, where=valid)
    np.divide(s2*t0-s1*t1, determinant, out=local, where=valid)
    intercept = local-slope*bins[left]
    carrier = np.full(len(row), np.nan)
    rows = row[valid]; cols = peak[valid]
    denominator = 2*(power[rows, cols-1]+power[rows, cols+1]-2*power[rows, cols])
    valid[rows[denominator == 0]] = False
    rows = row[valid]; cols = peak[valid]
    denominator = 2*(power[rows, cols-1]+power[rows, cols+1]-2*power[rows, cols])
    carrier[rows] = bins[cols]+(power[rows, cols-1]-power[rows, cols+1])/denominator
    return (np.where(valid, slope, np.nan).astype(float), np.where(valid, intercept, np.nan),
            carrier, valid, bins[left], bins[right], expanded, power)
