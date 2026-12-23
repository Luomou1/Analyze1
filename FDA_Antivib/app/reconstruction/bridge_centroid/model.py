"""BridgeV2 的反射干涉模型、参考块与分块高度相关。内部长度单位为 μm。"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg
from scipy.signal import hilbert

EPS = np.finfo(float).eps
TINY = np.finfo(float).tiny
TAU = 2 * np.pi


def center_rows(values):
    return values - values.mean(axis=1, keepdims=True)


def row_square(values):
    return np.einsum("ij,ij->i", values, values)


def row_unit(values):
    return values / np.maximum(np.sqrt(row_square(values)), EPS)[:, None]


def symmetric(values):
    return (values + values.T) * .5


def pinv_absolute(values, tolerance):
    return linalg.pinv(values, atol=tolerance, rtol=0, check_finite=False)


def contiguous_band(power, peak, fraction):
    threshold = fraction * power[peak]
    left = right = peak
    while left > 0 and power[left - 1] >= threshold:
        left -= 1
    while right + 1 < len(power) and power[right + 1] >= threshold:
        right += 1
    return left, right


@dataclass(frozen=True)
class References:
    raw: np.ndarray
    variance: np.ndarray
    coordinates: np.ndarray

    @property
    def noise(self):
        return np.sqrt(self.variance)[:, None]

    def subset(self, rows, frames=slice(None)):
        return References(self.raw[rows, :][:, frames], self.variance[rows], self.coordinates[rows, :])

    def envelope(self):
        return np.abs(hilbert(self.raw - np.median(self.raw, axis=1, keepdims=True), axis=1))


def sample_references(cube, limit):
    count = 24
    rows, cols, frames = cube.shape
    radius = min(2, max(1, min(rows, cols) // (2 * count)))

    def pick(length):
        indices = np.floor((np.arange(count) + .5) * length / count).astype(int)
        return np.unique(np.clip(indices, radius, length - 1 - radius))

    row, col = np.meshgrid(pick(rows), pick(cols), indexing="ij")
    row, col = row.ravel(), col.ravel()
    center = cube[row, col, :].astype(np.float32, copy=False).astype(float)
    unclipped = center.max(axis=1) < limit
    ac = center_rows(center)
    norm = np.sqrt(np.maximum(row_square(ac), 1e-12))
    raw = center.copy()
    samples = np.ones(len(row), dtype=int)
    # 任一对称邻点跨过台阶或饱和时，整对都不加入平均。
    for dy in range(radius + 1):
        for dx in range(1 if dy == 0 else -radius, radius + 1):
            plus = cube[row + dy, col + dx, :].astype(np.float32, copy=False).astype(float)
            minus = cube[row - dy, col - dx, :].astype(np.float32, copy=False).astype(float)
            a, b = center_rows(plus), center_rows(minus)
            r1 = np.einsum("ij,ij->i", ac, a) / (norm * np.sqrt(np.maximum(row_square(a), 1e-12)))
            r2 = np.einsum("ij,ij->i", ac, b) / (norm * np.sqrt(np.maximum(row_square(b), 1e-12)))
            use = (plus.max(axis=1) < limit) & (minus.max(axis=1) < limit) & (r1 > .65) & (r2 > .65)
            raw[use] += plus[use] + minus[use]
            samples[use] += 2
    raw /= samples[:, None]
    tail = min(12, max(4, frames // 6))
    edges = np.concatenate((np.diff(raw[:, :tail]), np.diff(raw[:, -tail:])), axis=1)
    mad = np.median(np.abs(edges - np.median(edges, axis=1, keepdims=True)), axis=1)
    sigma = np.maximum(mad / .95387255, (.22 if limit == 255 else 1.) / np.sqrt(samples))
    use = unclipped & (np.ptp(raw, axis=1)**2 > 36 * sigma**2)
    if use.sum() < 24:
        use = unclipped
    if use.sum() < 16:
        raise ValueError("有效、未饱和的对称参考块少于 16 个。")
    return References(raw[use], sigma[use]**2, np.column_stack((row[use], col[use])))


def photon_support(ref, *, diagnostics=False):
    env = ref.envelope()
    peaks = env.max(axis=1, keepdims=True)
    count = ((env > 4.5 * ref.noise) & (env > .035 * peaks)).sum(axis=0)
    threshold = max(6, int(.02 * len(env)))
    lit = count >= threshold
    closed = np.convolve(lit, np.ones(3), mode="same") > 0
    closed = np.convolve(closed, np.ones(3), mode="same") == 3
    opened = np.convolve(closed, np.ones(5), mode="same") == 5
    visible = np.convolve(opened, np.ones(5), mode="same") > 0
    if not diagnostics:
        return visible
    # 分选只作用于显示副本，逐帧计数沿用筛选时的原灰度门限。
    peak_frame = env.argmax(axis=1)
    order = np.argsort(peak_frame, kind="stable")
    normalized = np.divide(env, peaks, out=np.zeros_like(env), where=peaks > 0)
    return visible, dict(matrix=normalized[order], peakFrame=peak_frame[order]+1,
                         peakValue=peaks[order, 0], coordinates=ref.coordinates[order]+1,
                         count=count, threshold=threshold, visible=visible.copy())


def initial_bandwidth(raw, step, wavelength):
    n_fft = 1 << (4 * raw.shape[1] - 1).bit_length()
    power = (np.abs(np.fft.rfft(center_rows(raw), n=n_fft))**2).mean(axis=0)
    tail = int(np.floor(.85 * power.size + .5)) - 1
    amplitude = np.sqrt(np.maximum(power - np.median(power[tail:]), 0))
    q = np.arange(power.size) * TAU / (n_fft * step)
    amplitude[q < np.pi / wavelength] = 0
    peak = int(amplitude.argmax())
    if amplitude[peak] <= 0:
        raise ValueError("缺少可识别条纹谱。")
    left, right = contiguous_band(amplitude, peak, .5)
    return wavelength * max(q[1], q[right] - q[left] + q[1]) / q[peak]


def optical_spectrum(period, step, wavelength, width, phase, *, derivative=False):
    q = np.arange(1, max(3, int(period / (2 * step))) + 1) * (TAU / period)
    offset = (2 * TAU / q - wavelength) / width
    exponent = 4 * np.log(2) * offset**2
    v = np.exp(-exponent) / q**2
    normalizer = v.sum()
    if not (np.isfinite(normalizer) and normalizer > 0):
        raise ValueError("光谱超出可采样频带。")
    amplitude = v / normalizer
    rotation = np.exp(1j * phase)
    if derivative:
        dw = 2 * exponent * v / normalizer
        return q, amplitude * rotation, (dw - amplitude * dw.sum()) * rotation
    return q, amplitude * rotation


class ReferenceTable:
    """周期 FFT 模板。分别对波形和一阶导数做 Hermite 插值。"""
    size = 4096

    def __init__(self, q, spectrum, period):
        self.period = period
        self.dt = period / self.size
        bins = np.rint(q * period / TAU).astype(int)
        omega = bins * (TAU / period)
        packed = np.zeros((3, self.size), dtype=complex)
        packed[:, bins] = np.vstack((spectrum, 1j * omega * spectrum, -omega**2 * spectrum))
        values = self.size * np.fft.ifft(packed, axis=1).real
        self.values = np.concatenate((values, values[:, :1]), axis=1)

    def at(self, delay, *, derivative=False):
        u = np.remainder(delay, self.period) / self.dt
        floor = np.floor(u)
        i = floor.astype(np.intp) % self.size
        a = u - floor
        a2 = a * a
        a3 = a2 * a
        h00 = 2 * a3 - 3 * a2 + 1
        h10 = (a3 - 2 * a2 + a) * self.dt
        h01, h11 = 1 - h00, (a3 - a2) * self.dt
        g, dg, d2g = self.values
        wave = h00 * g[i] + h10 * dg[i] + h01 * g[i+1] + h11 * dg[i+1]
        if derivative:
            return wave, h00 * dg[i] + h10 * d2g[i] + h01 * dg[i+1] + h11 * d2g[i+1]
        return wave


def reference_residual(raw, axis, height, table):
    wave, derivative = table.at(axis[None, :] - height[:, None], derivative=True)
    centered = center_rows(wave)
    gain = (np.einsum("ij,ij->i", centered, center_rows(raw)) /
            np.maximum(row_square(centered), 1e-12))[:, None]
    background = raw.mean(axis=1, keepdims=True) - gain * wave.mean(axis=1, keepdims=True)
    return raw - (background + gain * wave), gain, wave, derivative


def nuisance(jac, unit):
    jac = center_rows(jac)
    return jac - np.einsum("ij,ij->i", jac, unit)[:, None] * unit


def refine_references(raw, axis, height, table, iterations):
    for _ in range(iterations):
        residual, amp, wave, derivative = reference_residual(raw, axis, height, table)
        centered = center_rows(wave)
        jac = center_rows(-amp * derivative)
        jac -= centered * (np.einsum("ij,ij->i", jac, centered) /
                           np.maximum(row_square(centered), 1e-12))[:, None]
        move = np.einsum("ij,ij->i", jac, residual) / (row_square(jac) + 1e-12)
        move = np.clip(move, -.05, .05)
        height = height + move
        if np.max(np.abs(move)) < 1e-7:
            break
    return height


def fringe_field(axis, height, q, spectrum, *, derivative=False):
    sample = np.exp(1j * axis[:, None] * q)
    delay = np.exp(-1j * height[:, None] * q)
    coefficient = delay * spectrum
    wave = center_rows((coefficient @ sample.T).real)
    if derivative:
        return wave, ((coefficient * (1j * q)) @ sample.T).real, sample, delay
    return wave


def amplitude(wave, raw):
    gain = np.einsum("ij,ij->i", wave, raw) / np.maximum(row_square(wave), 1e-14)
    return gain[:, None]


def whole_height(raw, z, q, spectrum, frame_indices=None):
    """按像素分批最大化归一化相关，避免建立整场的候选高度矩阵。"""
    step = TAU / (32 * q.max())
    grid = z.min() + step * np.arange(int(np.ptp(z) / step) + 1)
    samples = np.exp(1j * z[:, None] * q)
    samples -= samples.mean(axis=0)
    u, r = linalg.qr(np.column_stack((samples.real, -samples.imag)),
                     mode="economic", check_finite=False)
    phase = spectrum[:, None] * np.exp(-1j * q[:, None] * grid)
    dictionary = r @ np.vstack((phase.real, phase.imag))
    template = (dictionary / np.maximum(np.linalg.norm(dictionary, axis=0), EPS)).astype(np.float32)
    decoder = u.T.astype(np.float32)
    height = np.full(len(raw), np.nan)
    stride = max(64, min(4096, 2_000_000 // grid.size))
    for start in range(0, len(raw), stride):
        block = raw[start:start + stride]
        if frame_indices is not None:
            block = block[:, frame_indices]
        y = center_rows(block.astype(np.float32, copy=False)).T
        corr = template.T @ (decoder @ y)
        idx = corr.argmax(axis=0)
        col = np.arange(idx.size)
        peak = corr[idx, col]
        left = corr[np.maximum(0, idx - 1), col]
        right = corr[np.minimum(grid.size - 1, idx + 1), col]
        offset = (left - right) / (2 * np.minimum(-np.finfo(np.float32).eps, left - 2 * peak + right))
        offset[(idx == 0) | (idx == grid.size - 1)] = 0
        out = grid[idx] + step * offset.astype(float)
        noise = np.maximum(1/12, ((y*y).sum(axis=0, dtype=float) - peak.astype(float)**2) / max(len(z) - 3, 1))
        out[peak <= np.sqrt(2 * np.log(grid.size / .01) * noise)] = np.nan
        height[start:start + len(out)] = out
    return height
