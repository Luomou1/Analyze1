"""从条纹窗估计帧间位移和相干包的积分约束。"""
from types import SimpleNamespace
import numpy as np
from scipy.fft import rfft
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import null_space


def initial(cube, step):
    n = cube.shape[-1]
    if n < 24 or min(cube.shape[:2]) < 12:
        raise ValueError('窗口相移需要足够的空间参考点及至少 24 帧')
    raw = cube[4::12, 4::12].astype(float).reshape(-1, n)
    dc = np.median(raw, axis=1, keepdims=True)
    z = raw - dc
    envelope = abs(hilbert(z, axis=1))
    tails = np.c_[np.diff(raw[:, :12], axis=1), np.diff(raw[:, -12:], axis=1)]
    sig = np.maximum(tails.std(axis=1) / np.sqrt(2), 1.0)
    active = ((envelope > 10 * sig[:, None]) & (envelope > 0.2 * envelope.max(axis=1)[:, None])).sum(0) >= max(8, int(0.02 * len(z)))
    edges = np.diff(np.r_[False, active, False].astype(int))
    a, b = (np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
    if not len(a):
        raise ValueError('没有连续条纹支持')
    j = np.argmax(b - a)
    support = np.zeros(n, bool)
    support[a[j]:b[j]] = True
    period = n * step
    lo = 4 * np.pi * np.sqrt(1 - 0.3 ** 2) / 0.72
    hi = 4 * np.pi / 0.43
    bins = np.arange(max(1, int(np.floor(lo * period / (2 * np.pi))) - 2), int(np.ceil(hi * period / (2 * np.pi))) + 3)
    if len(bins) < 5 or bins[-1] >= n // 2 or 2 * len(bins) + 1 > n:
        raise ValueError('名义步长和帧数不能分辨本机光学频带')
    spec = abs(rfft(z, axis=1)[:, bins]) ** 2
    power = np.maximum(0, np.median(spec - (n * sig ** 2)[:, None], axis=0))
    if not np.any(power > 0):
        raise ValueError('条纹功率未超过噪声')
    return SimpleNamespace(axis=np.arange(n) * step, frequency=2 * np.pi * bins / period, source=np.sqrt(power), support=support)


def recover(raw, c, step, carrier=None):
    n = raw.shape[-1]
    obs = raw[4::12,4::12].astype(float).reshape(-1,n)
    data = obs - np.median(obs, axis=1, keepdims=True)
    analytic = hilbert(data, axis=1)
    envelope = gaussian_filter1d(abs(analytic), 1.5, axis=1)
    fft = abs(rfft(data, axis=1)) ** 2
    bins = c.frequency * n * step / (2 * np.pi)
    lo, hi = (int(round(bins[0])), int(round(bins[-1])))
    peak = fft[:, lo:hi + 1].argmax(axis=1) + lo
    p = np.arange(len(peak))
    valid = (peak > lo) & (peak < hi) & (obs.max(axis=1) < 4095) & (fft[p, peak] > 16 * (0.07 * 4095) ** 2)
    if not valid.any():
        raise ValueError('没有可用的非饱和条纹参考像素')
    a, b, d = (fft[p[valid], peak[valid] + i] for i in (-1, 0, 1))
    q = (2 * np.pi * np.mean(peak[valid] + 0.5 * (a - d) / (a - 2 * b + d)) / (n * step)
         if carrier is None else carrier)
    if not np.isfinite(q):
        raise ValueError('无有效条纹载频')
    amplitude = envelope.max(axis=1)
    period = 2 * np.pi / (q * step)
    # 窗宽覆盖约两周期；邻窗共享观测，每对帧的位移由多个窗口交叉估计。
    half = int(round(period))
    size = 2 * half + 1
    samples = [[] for _ in range(n - 1)]
    for center in range(half, n - half, 3):
        sl = slice(center - half, center + half + 1)
        selected = valid & (envelope[:, center] > 0.55 * amplitude)
        if selected.sum() < 32:
            continue
        a = envelope[selected, sl]
        target = data[selected, sl]
        angle = q * (c.axis[sl] - c.axis[center])

        def response(theta):
            cs = a * np.cos(theta)
            sn = a * np.sin(theta)
            v = (cs * cs).sum(1)
            u = (sn * sn).sum(1)
            cross = (cs * sn).sum(1)
            r = (cs * target).sum(1)
            s = (sn * target).sum(1)
            det = v * u - cross ** 2
            if np.any(det <= np.finfo(float).eps * v * u):
                raise ValueError('局部窗口的正弦和余弦分量不能分辨')
            aa = (u * r - cross * s) / det
            bb = (v * s - cross * r) / det
            pred = cs * aa[:, None] + sn * bb[:, None]
            derivative = -sn * aa[:, None] + cs * bb[:, None]
            return (target - pred, derivative)
        for _ in range(24):
            res, der = response(angle)
            delta = (res * der).sum(0) / np.maximum((der ** 2).sum(0), 1)
            delta -= delta[half]
            if max(abs(delta)) < 1e-06:
                break
            angle += np.clip(delta, -0.2, 0.2)
        for index, dz in enumerate(np.diff(angle) / q):
            # 舍弃两端，局部常相位模型在窗中心有更均衡的前后帧。
            if 1 <= index < size - 2:
                samples[center - half + index].append(dz)
    increments = np.diff(c.axis).copy()
    observed = []
    for i, estimates in enumerate(samples):
        if c.support[i] and c.support[i + 1] and (len(estimates) >= 2):
            increments[i] = np.median(estimates)
            observed.append(i)
    if not observed:
        raise ValueError('相移窗无共同观测')
    axis = np.r_[0, np.cumsum(increments)]
    axis += np.median((c.axis - axis)[c.support])
    return axis, dict(carrier_rad_um=q, observed_pair_indices=observed)


def correct_sampling_frequency(cube, nominal, first_axis, step, extent):
    """在预估的不等距采样点上解实数傅里叶系数，消除快慢步进对时间谱峰的展宽。"""
    residual = first_axis - nominal.axis
    high_frequency = residual - gaussian_filter1d(residual, extent/step, mode='nearest')
    sampling_axis = nominal.axis + high_frequency
    q = nominal.frequency
    phase = sampling_axis[:, None] * q
    design = np.column_stack((np.ones(len(sampling_axis)), np.cos(phase), np.sin(phase)))
    raw = cube[4::12, 4::12].astype(float).reshape(-1, len(sampling_axis))
    u, singular, vt = np.linalg.svd(design, full_matrices=False)
    if singular[-1] <= singular[0]/1e6:
        raise ValueError('非均匀频谱设计矩阵病态')
    coefficients = raw @ ((vt.T / singular) @ u.T).T
    power = coefficients[:, 1:1+len(q)]**2 + coefficients[:, 1+len(q):]**2
    pixel = np.arange(len(raw))
    peak = power.argmax(axis=1)
    valid = ((peak > 0) & (peak < len(q)-1) & (raw.max(axis=1) < 4095)
             & (power[pixel, peak] * len(sampling_axis)**2 / 4 > 16*(.07*4095)**2))
    pixel, peak = pixel[valid], peak[valid]
    a, b, c = (power[pixel, peak+i] for i in (-1,0,1))
    curvature = a-2*b+c
    usable = curvature < 0
    if not usable.any():
        raise ValueError('非均匀频谱缺少可插值的内部极大值')
    refined = q[peak[usable]] + .5*(a[usable]-c[usable])/curvature[usable]*(q[1]-q[0])

    # 按波包到达帧分组，以各组的谱峰变动估计两种载频估计的组合权重。
    indices = pixel[usable]
    centered = raw[indices] - np.median(raw[indices],axis=1,keepdims=True)
    bins = np.rint(q*(len(sampling_axis)*step)/(2*np.pi)).astype(int)
    uniform_power = abs(rfft(centered,axis=1)[:,bins])**2
    peak = uniform_power.argmax(axis=1)
    rows = np.arange(len(peak))
    keep = (peak>0)&(peak<len(q)-1)&(uniform_power[rows,peak]>16*(.07*4095)**2)
    if keep.sum()<32:
        raise ValueError('两个谱估计共同有效的参考像素不足')
    rows,peak=rows[keep],peak[keep]
    a,b,c = (uniform_power[rows,peak+i] for i in (-1,0,1))
    curvature = a-2*b+c
    good = curvature<0
    if good.sum()<32:
        raise ValueError('共同频谱峰不可插值')
    uniform = q[peak[good]]+.5*(a[good]-c[good])/curvature[good]*(q[1]-q[0])
    nonuniform = refined[keep][good]
    burst = gaussian_filter1d(abs(hilbert(centered[keep][good],axis=1))**2,2,axis=1).argmax(axis=1)
    groups = max(3,int(np.ceil((np.percentile(burst,95)-np.percentile(burst,5))*step/extent*2)))
    groups = min(len(burst),groups)
    packets = np.array_split(np.argsort(burst,kind='stable'),groups)
    estimates = np.array([[uniform[g].mean(),nonuniform[g].mean()] for g in packets])
    difference = estimates[:,1]-estimates[:,0]
    variation = np.var(difference)
    if variation < 1e-12:
        weight = 1.
    else:
        cov = np.mean((estimates[:,0]-estimates[:,0].mean())*(difference-difference.mean()))
        weight = float(np.clip(-cov/variation,0.,1.))
    observed = uniform+weight*(nonuniform-uniform)
    return float(observed.mean())


def packet_envelope(frames, frequency, source, step):
    # 以相干包能量面积除以峰值得到等效长度。相邻观测区按包络重叠，
    # 每个自由坐标更新在这些权重下的平均值为零，保留实测的区间位移。
    delay = np.arange(-frames, frames + 1) * step / 4
    energy = abs(np.exp(1j * delay[:, None] * frequency) @ source) ** 2
    delay -= delay[energy.argmax()]
    extent = float(np.trapezoid(energy, delay) / energy.max())
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError('条纹能量不足以确定坐标约束')
    return delay,energy,extent


def packet_overlap(cube):
    n = cube.shape[-1]
    traces = cube[4::12, 4::12].astype(float).reshape(-1,n)
    traces -= np.median(traces,axis=1,keepdims=True)
    power = abs(hilbert(traces, axis=1))**2
    noise = np.median(np.column_stack((power[:,:12],power[:,-12:])),axis=1) / np.log(2)
    energy = np.maximum(gaussian_filter1d(power,1.5,axis=1)-noise[:,None],0)
    energy /= np.maximum(energy.sum(axis=1),1)[:,None]
    return energy.T @ energy


def position_constraints(overlap, measured_axis, delay, response, extent):

    def basis(indices):
        values, vectors = np.linalg.eigh(overlap[np.ix_(indices,indices)])
        positive = values[values>0]
        if len(positive)<2:
            raise ValueError('时间参考观测的独立维数不足')
        fractions = positive / positive.sum()
        # 归一化特征值的熵对应有效观测维数。所有采集使用同一个判据。
        rank = max(2,int(np.rint(np.exp(-np.sum(fractions*np.log(fractions))))))
        principal = vectors[:,-2:]
        coordinates = measured_axis[indices]
        centers = np.linspace(coordinates.min(),coordinates.max(),
                              max(2,int(np.ceil(np.ptp(coordinates)/extent))))
        packets = np.interp(coordinates[None,:]-centers[:,None],delay,response,left=0,right=0)
        if np.any(packets.sum(axis=1)<=0):
            raise ValueError('部分波包位置缺少观测')
        packets /= packets.sum(axis=1,keepdims=True)
        # 其余约束只取与两个主观测方向独立的局部位移，避免重复计数。
        remainder = packets - (packets @ principal) @ principal.T
        _, singular, right = np.linalg.svd(remainder,full_matrices=False)
        extra = min(rank-2,int((singular>singular[0]*1e-9).sum()))
        return null_space(np.vstack((principal.T,right[:extra])))

    return basis


def temporal_reference(cube,step,nominal):
    first,_=recover(cube,nominal,step)
    delay,response,extent=packet_envelope(len(first),nominal.frequency,nominal.source,step)
    q=correct_sampling_frequency(cube,nominal,first,step,extent)
    axis,observations=recover(cube,nominal,step,carrier=q)
    return axis,observations,delay,response,extent
