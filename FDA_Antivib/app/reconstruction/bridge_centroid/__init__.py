"""BridgeV2 重心版的原生重建入口。"""

from functools import partial

import numpy as np
from scipy.interpolate import CubicSpline, interp1d
from threadpoolctl import threadpool_limits

from ..bridge_config import (
    ARMA21_REFIT, ARMA21_REFIT_DAMPED, ARMA_ORDERS, CENTROID, CENTROID_MODES, INTERVAL_MODES,
)
from .arma import predict_gaps
from .clock import optical_clock
from .intervals import continuous_support, fit_intervals, interval_clock
from .islands import bridge_clock, detect_islands
from .joint import SpectrumGauge, joint_fit, observable
from .model import EPS, TAU, amplitude, center_rows, initial_bandwidth, optical_spectrum, photon_support, sample_references, whole_height


def _spectrum_start(ref, step, center, wavelength, width, phase, isolated):
    n = ref.raw.shape[1]
    period = step * 2 * n
    q_full, initial = optical_spectrum(period, step, wavelength, width, phase)
    active = np.abs(initial) >= np.abs(initial).max() * 1e-3
    q, spectrum = q_full[active], initial[active]
    if len(q) < 5:
        nearest = int(np.argmin(np.abs(q_full - center)))
        limits = slice(max(0, nearest - 3), nearest + 4)
        q, spectrum = q_full[limits], initial[limits]
    if not (len(q) >= 3 and q[0] < center < q[-1]):
        raise ValueError("有效谱带不包含给定的波数矩。")

    packet = np.maximum(ref.envelope()**2 - 2 * ref.variance[:, None], 0)
    t0 = np.arange(n) * step
    center0 = (packet @ t0) / np.maximum(packet.sum(axis=1), EPS)
    energy = packet * (packet > 2 * np.log(n) * ref.variance[:, None])
    radius = np.sqrt((energy * (t0 - center0[:, None])**2).sum(axis=1) /
                     np.maximum(energy.sum(axis=1), EPS))
    snr = packet.max(axis=1) / ref.variance
    aperture = np.median(radius * np.sqrt(2 * np.log(np.maximum(snr, np.e))))
    spacing = max(1, int(np.floor(np.pi / (max(aperture, step) * (TAU / period)) + .5)))
    knots = np.unique(np.r_[np.arange(0, len(q), spacing), len(q) - 1])
    eye = np.eye(len(knots))
    basis = interp1d(q[knots], eye, axis=0, assume_sorted=True)(q)
    if not isolated and len(knots) >= 4:
        basis = (basis + CubicSpline(q[knots], eye)(q)) / 2
    basis *= np.abs(spectrum)[:, None]
    basis /= np.maximum(np.linalg.norm(basis, axis=0), EPS)
    gauge = SpectrumGauge(q, center, basis)
    return q, gauge.apply(spectrum), gauge


def _representative_traces(ref, active, z, heights, q, spectrum, groups):
    """每个有独立参考集的条纹包选一个调制度最强的参考块画原灰度和拟合。"""
    strength = np.ptp(ref.raw, axis=1) / ref.variance**.5
    chosen = np.array([indices[np.argmax(strength[indices])] for indices in groups])
    traced = ref.raw[chosen]
    coeff = np.exp(-1j * heights[chosen, None] * q) * spectrum
    # 按拟合出的非等距位置求复干涉场。包络与波形共享增益、背景和频谱。
    field = coeff @ np.exp(1j * q[:, None] * z)
    unit_wave = field.real
    fit_wave = unit_wave[:, active]
    fit_reading = traced[:, active]
    gain = np.maximum(0, amplitude(center_rows(fit_wave), center_rows(fit_reading)))
    dc = (fit_reading - gain * fit_wave).mean(axis=1, keepdims=True)
    return {"coordinates": ref.coordinates[chosen], "frames_used": active,
            "intensity": traced, "estimate": dc + gain * unit_wave,
            "background": dc[:, 0], "envelope": gain * np.abs(field)}


def _alignment(ref, active, observed, z, heights, step, q, spectrum):
    """按高度分成三组，各取一条调制信噪比较高的参考曲线，前后共用同一套参数。"""
    by_height = np.argsort(heights, kind="stable")
    strength = np.ptp(ref.raw, axis=1) / np.sqrt(ref.variance)
    chosen = np.array([part[np.argmax(strength[part])] for part in np.array_split(by_height, 3)])
    h = heights[chosen, None]
    raw = ref.raw[chosen]
    u = z[None, :] - h
    nominal = step * np.arange(z.size)[None, :] - h
    field = (np.exp(-1j * h * q) * spectrum) @ np.exp(1j * q[:, None] * z[active])
    gain = np.maximum(0., amplitude(center_rows(field.real), center_rows(raw[:, active])))
    dc = (raw[:, active] - gain * field.real).mean(axis=1, keepdims=True)
    normalized = np.divide(raw - dc, gain, out=np.full_like(raw, np.nan), where=gain > 0)
    # 失去位置支持时两幅对照均留空，不用暗区外推值代替测量。
    u[:, ~observed] = np.nan
    nominal[:, ~observed] = np.nan
    if observed.any():
        extent = np.r_[u[:, observed].ravel(), nominal[:, observed].ravel()]
        grid = np.linspace(extent.min(), extent.max(), max(512, 8 * len(z)))
        wave = (np.exp(1j * grid[:, None] * q) @ spectrum).real
    else:
        grid = wave = np.empty(0)
    return dict(coordinates=ref.coordinates[chosen]+1, raw=raw, normalized=normalized,
                dc=dc, gain=gain, nominalNm=1000 * nominal, estimatedNm=1000 * u,
                gridNm=1000 * grid, common=wave)


def extend_ends(initial, fitted, observed):
    """只平移首尾预测段。交界步长也取自初值，内部暗区和有效帧保持原样。"""
    extended = fitted.copy()
    ids = np.flatnonzero(observed)
    if ids.size:
        a, b = ids[0], ids[-1]
        extended[:a] = fitted[a] + (initial[:a] - initial[a])
        extended[b+1:] = fitted[b] + (initial[b+1:] - initial[b])
    return extended


def _run(cube, step, k0, limit, k0_source, valid_pixels, progress, mode):
    improved = mode in INTERVAL_MODES
    n = cube.shape[-1]
    center = 2 * k0
    wavelength, fringe = 2 * TAU / center, TAU / center
    ref = sample_references(cube, limit)
    visible, envelope = photon_support(ref, diagnostics=True)
    if visible.sum() < 4:
        raise ValueError("有条纹的曝光少于四帧。")
    width = initial_bandwidth(ref.raw, step, wavelength)
    islands, strict, closed, reason, min_neck = detect_islands(ref, visible, counts=envelope if improved else None)
    # 局部波包、全帧和留出对照共享所选初始化方法。重新拟合暗区只发生在联合优化后。
    adaptive_damping = mode == ARMA21_REFIT_DAMPED
    use_arma = mode in (ARMA21_REFIT, ARMA21_REFIT_DAMPED)
    interval_init = partial(interval_clock, use_arma=use_arma) if improved else None
    bridge = (bridge_clock(ref, islands, strict, closed, step, wavelength, width, interval_init=interval_init)
              if len(islands) >= 2 else None)
    if improved:
        # 全帧初始化先保留全部严格达标帧。只有进入联合拟合前才去掉孤立短段。
        init_mask = strict if bridge is None else np.isin(np.arange(n), bridge.active_frames)
        clock = interval_init(ref, step, wavelength, width, init_mask)
        keep = continuous_support(init_mask)
        active = np.flatnonzero(keep)
        z = clock.position
        seed = bridge if bridge is not None else clock
        width, phase, dynamic = seed.width, seed.phase, seed.dynamic
        envelope.update(visible=keep, strict=strict, isolated=init_mask & ~keep)
    elif bridge is None:
        clock = optical_clock(ref, step, wavelength, width, visible)
        z, width, phase = clock.position, clock.width, clock.phase
        oscillator, dynamic = clock.oscillator, clock.dynamic or bool(len(clock.oscillator))
        active = np.flatnonzero(visible)
        basis = constraint = None
    else:
        z, width, phase = bridge.position, bridge.width, bridge.phase
        oscillator, dynamic = np.empty(0), bridge.dynamic
        active, basis, constraint = bridge.active_frames, bridge.basis, bridge.constraint
    initial = z.copy()
    q, spectrum, gauge = _spectrum_start(ref, step, center, wavelength, width, phase, bridge is not None)
    initial_spectrum = spectrum.copy()
    sampled = ref
    if bridge is None:
        all_h = (whole_height(ref.raw[:, active], z[active], q, spectrum) if improved
                 else whole_height(ref.raw, z, q, spectrum))
        selected = np.flatnonzero(np.isfinite(all_h))
        height = all_h[selected]
        groups = [np.arange(len(height))]
    else:
        used, init_h, groups = [], [], []
        offset = 0
        for pixels, core in zip(bridge.pixel_groups, bridge.cores, strict=True):
            candidate = whole_height(ref.raw[pixels, :][:, core], z[core], q, spectrum)
            mask = np.isfinite(candidate)
            used.append(pixels[mask])
            init_h.append(candidate[mask])
            if np.any(mask):
                groups.append(np.arange(offset, offset + int(mask.sum())))
                offset += int(mask.sum())
        selected, height = np.concatenate(used), np.concatenate(init_h)
    if len(height) < 8:
        raise ValueError("可测参考曲线少于八条。")
    if progress:
        progress(38)
    ref = ref.subset(selected)
    fit_refs = ref.subset(slice(None), active)
    if improved:
        cores = bridge.cores if bridge is not None else [active]
        # 仅当不同波包之间有缺口时重算内部间隔，首尾孤立帧不触发预测。
        z, height, spectrum, fit, observed, edges, sd, step_sd, anchor = fit_intervals(
            fit_refs, clock.intervals, height, q, spectrum, gauge, dynamic, active, cores,
            adaptive_damping=adaptive_damping)
        if mode in ARMA_ORDERS:
            if clock.arma is not None:
                fit["initialArma"] = clock.arma
            fitted = z
            z, prediction = predict_gaps(fitted, edges, cores, step, ARMA_ORDERS[mode])
            fit["gapPrediction"] = prediction
            if prediction is not None:
                # 暗区累计位移改变后，下游参考块和扫描坐标共同平移，保持段内光程差。
                if len(groups) != len(cores):
                    raise ValueError("存在缺少有效参考块的独立条纹段。")
                height = height.copy()
                for group, core in zip(groups, cores, strict=True):
                    height[group] += z[core[0]] - fitted[core[0]]
        fit["isolatedFrames"] = np.flatnonzero(init_mask & ~keep)
    else:
        z_fitted, height, spectrum, fit, information = joint_fit(
            fit_refs, z[active], height, q, spectrum, gauge, dynamic, oscillator, active, basis, constraint)
        z = z.copy()
        z[active] = z_fitted
    fit["motionUpdateNm"] = 1000 * (z - initial)
    fit["activeFrames"] = active
    if progress:
        progress(76)

    if not improved:
        observed = np.zeros(n, dtype=bool)
        edges = np.zeros(n - 1, dtype=bool)
        sd, step_sd = np.full(n, np.nan), np.full(n - 1, np.nan)
        if bridge is None:
            obs, sub_edges, sub_sd, sub_step_sd, anchor_local = observable(information, fringe)
            observed[active], sd[active], anchor = obs, sub_sd, active[anchor_local]
            adjacent = np.flatnonzero(np.diff(active) == 1)
            edges[active[adjacent]], step_sd[active[adjacent]] = sub_edges[adjacent], sub_step_sd[adjacent]
        else:
            for core in bridge.cores:
                loc = np.searchsorted(active, core)
                obs, sub_edges, sub_sd, sub_step_sd, _ = observable(information[np.ix_(loc, loc)], fringe)
                observed[core], sd[core] = obs, sub_sd
                edges[core[:-1]], step_sd[core[:-1]] = sub_edges, sub_step_sd
            support_score = np.full(n, -np.inf)
            support_score[active] = np.diag(information)
            support_score[~observed] = -np.inf
            anchor = int(np.argmax(support_score))

    model_nm = 1000 * (z - z[anchor])
    position_nm = np.where(observed, model_nm, np.nan)
    steps_nm = np.where(edges, np.diff(model_nm), np.nan)
    saturated = cube.max(axis=2) >= limit
    if observed.sum() >= 4:
        full_h = whole_height(cube.reshape(-1, n), z[observed], q, spectrum, np.flatnonzero(observed))
        full_h = 1000 * full_h.reshape(cube.shape[:2])
    else:
        full_h = np.full(cube.shape[:2], np.nan)
    full_h[saturated] = np.nan
    power = abs(spectrum)**2
    moment = q @ power / power.sum()
    if not np.isfinite(moment) or abs(moment - center) > 1e-7 * center:
        raise ValueError("联合拟合未能保持指定的重心 K0。请核对波数、步长与条纹频带。")

    # 求高和观测判定已经结束。延拓仅供单独的诊断图和工作表使用。
    display_z = z if improved else extend_ends(initial, z, observed)
    if progress:
        progress(92)
    from .validation import compare_references, reference_errors
    errors = reference_errors(fit_refs.raw, z[active], height, q, spectrum)
    validation = compare_references(sampled, observed, step, k0, bridge is not None, interval_init=interval_init,
                                    adaptive_damping=adaptive_damping)
    diagnostics = {
        "algorithm": mode.replace("_", "-"), "gaugePower": 2, "k0Source": k0_source,
        "commonK0RadPerUm": k0, "commonK0ValidPixels": valid_pixels, "saturatedPixels": int(saturated.sum()),
        "modelOriginNm": 1000 * z[anchor], "modelPositionNm": 1000 * (display_z - z[anchor]),
        "initialModelPositionNm": 1000 * initial, "initialSpectrum": initial_spectrum,
        "referenceErrors": errors, "validation": validation,
        "stepNm": steps_nm, "observed": observed, "stepObserved": edges,
        "positionStdNm": 1000 * sd, "stepStdNm": 1000 * step_sd,
        "envelope": envelope,
        "alignment": _alignment(ref, active, observed, z, height, step, q, spectrum),
        "spectralQradPerNm": q / 1000, "spectrum": spectrum, "qMomentRadPerNm": moment / 1000,
        "converged": fit["converged"], "termination": fit["termination"], "iterations": fit["iterations"], "fit": fit,
        "bridge": {"applied": bridge is not None, "islandCount": len(bridge.cores) if bridge else len(islands),
                   "splitReason": reason, "minSharedNeckFrames": min_neck,
                   "cores": tuple(bridge.cores) if bridge else ()},
        "waveforms": _representative_traces(ref, active, z, height, q, spectrum, groups),
    }
    return {"h": full_h, "z": position_nm, "d": diagnostics}


def reconstruct(cube, step_um, k0, maximum, k0_source, valid_pixels, progress=None, *, mode=CENTROID):
    """前端负责校验输入并用共用的 FFT 预览函数求自动 K0。"""
    if mode not in CENTROID_MODES:
        raise ValueError(f"未知重建模式：{mode}")
    with threadpool_limits(limits=2, user_api="blas"):
        return _run(cube, step_um, k0, maximum, k0_source, valid_pixels, progress, mode)
