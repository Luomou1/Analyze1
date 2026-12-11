"""在全部原始强度核验并精化相邻周期；不平滑高度、不把共同相位当机械位移。"""
from __future__ import annotations
import numpy as np
from scipy.signal import hilbert
from phase_direct_recovery import recover


def profile(raw: np.ndarray, z: np.ndarray, h: np.ndarray, context: dict,
            width: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """每像素剖面常背景/线性背景/正调制幅值，代价保持原始counts平方。"""
    d = z[None, :]-h[:, None]; u = np.clip(d/3, -1, 1)
    coefficients = context['source_coefficients']
    phase = context['q']*d+context['q']*context['gauge']+context['temporal_phase']
    derivative_phase = np.full(d.shape, context['q'])
    for i, c in enumerate(coefficients):
        phase += c*u**(i+1)
        derivative_phase += c*(i+1)*u**i/3*(abs(d)<3)
    envelope = np.exp(-.5*(d/width)**2)
    value = envelope*np.cos(phase)
    slope = -envelope*(d/width**2*np.cos(phase)+derivative_phase*np.sin(phase))
    time = np.linspace(-1, 1, len(z)); tp = float(time@time)
    centered = value-value.mean(axis=1, keepdims=True)-(value@time/tp)[:, None]*time
    target = raw-raw.mean(axis=1, keepdims=True)-(raw@time/tp)[:, None]*time
    power = np.sum(centered**2, axis=1)
    amplitude = np.sum(centered*target, axis=1)/np.maximum(power, 1e-20)
    residual = target-amplitude[:, None]*centered
    j = -amplitude[:, None]*slope
    j -= j.mean(axis=1, keepdims=True)+(j@time/tp)[:, None]*time
    j -= centered*(np.sum(j*centered, axis=1)/np.maximum(power, 1e-20))[:, None]
    cost = np.mean(residual**2, axis=1)
    cost[(amplitude<=0)|(power<1e-12)] = np.inf
    return cost, residual, j, amplitude


def recover_raw(raw: np.ndarray, step_um: float, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, dict]:
    """三周期候选同30次预算精化；原始强度择优，禁止用Sa/Sq或真值挑选。"""
    initial, eligible, diagnostic = recover(raw, step_um, shape, keep_internal=True)
    context = diagnostic.pop('_internal'); z = np.arange(raw.shape[1])*step_um
    data = context['phase_data']; train = context['training_pixels']
    power = np.maximum(abs(hilbert(raw[train]-raw[train].mean(axis=1, keepdims=True), axis=1))**2-2*38.**2, 0.)
    good = data['good'][train]; power *= good
    variance = np.sum(power*(z-data['envelope_heights_um'][train, None])**2, axis=1)/np.maximum(power.sum(axis=1), 1e-20)
    width = float(np.sqrt(2*np.median(variance)))
    if not np.isfinite(width) or width<step_um:
        raise ValueError('训练相干包宽度不支持原始周期核验')
    period = 2*np.pi/context['q']; candidates = []; costs = []; converged = []
    safe = np.where(eligible, initial, data['envelope_heights_um'])
    for branch in (-1, 0, 1):
        h = safe+branch*period
        for _ in range(30):
            before, residual, j, _ = profile(raw, z, h, context, width)
            info = np.sum(j*j, axis=1)
            update = np.divide(np.sum(j*residual, axis=1), info, out=np.zeros(len(raw)), where=info>1e-20)
            update = np.clip(update, -period/8, period/8)
            for _ in range(10):
                trial = h+update
                bad = profile(raw, z, trial, context, width)[0]>before
                if not bad.any():
                    break
                update[bad] *= .5
            accepted = profile(raw, z, h+update, context, width)[0]<=before
            h += np.where(accepted, update, 0.)
            if np.max(abs(update[eligible]))<1e-7:
                break
        cost, residual, j, _ = profile(raw, z, h, context, width)
        norm = np.linalg.norm(j, axis=1)*np.linalg.norm(residual, axis=1)
        stationary = abs(np.sum(j*residual, axis=1)) <= 1e-5*np.maximum(norm, 1e-20)
        candidates.append(h); costs.append(cost); converged.append(stationary)
    costs = np.array(costs); candidates = np.array(candidates); stationary = np.array(converged)
    chosen = np.argmin(costs, axis=0); columns = np.arange(len(raw))
    h = candidates[chosen, columns]; valid = eligible & np.isfinite(costs[chosen, columns]) & stationary[chosen, columns]
    diagnostic.update({'final_reconstruction': 'full original raw counts variable-projection; phase/envelope 3-branch initialization',
        'raw_branch_width_um': width, 'raw_selected_initialization_minus_zero_plus_counts': np.bincount(chosen, minlength=3).tolist(),
        'raw_selected_residual_rms_counts_median': float(np.sqrt(np.median(costs[chosen, columns][valid]))) if valid.any() else None,
        'raw_nonstationary_pixels': int((eligible & ~stationary[chosen, columns]).sum()),
        'raw_branch_global_minimum_certified': False, 'raw_count_likelihood_used': True})
    return np.where(valid, h, np.nan), valid, diagnostic
