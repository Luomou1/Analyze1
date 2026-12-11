"""单扫描相位的OPD固定响应、共同时间项及视场线性项竞争诊断。"""
from __future__ import annotations
import numpy as np
from scipy.linalg import null_space
from scipy.signal import detrend, hilbert


def prepare(raw: np.ndarray, step_um: float, xy: np.ndarray, noise: float = 38.,
            q_override: float | None = None, z_override: np.ndarray | None = None) -> dict:
    """每个像素独立取最大连续相干包；Hilbert变换的相关误差尚未校准。"""
    p, m = raw.shape; z = np.arange(m)*step_um
    if z_override is not None:
        z = np.asarray(z_override, float)
        if z.shape != (m,) or not np.isfinite(z).all() or np.any(np.diff(z)<=0):
            raise ValueError('诊断坐标必须与全部真实帧对应且严格递增')
    centered = detrend(raw, axis=1); wave = hilbert(centered, axis=1); amplitude = abs(wave)
    frequency = np.fft.rfftfreq(m, step_um)
    power = abs(np.fft.rfft(centered*np.hanning(m), axis=1))**2
    band = (frequency>2) & (frequency<5)
    q = float(2*np.pi*frequency[band][np.argmax(power[:, band].sum(axis=0))])
    if q_override is not None:
        q = q_override
    good = np.zeros((p, m), bool); phase = np.zeros((p, m)); heights = np.zeros(p)
    for i in range(p):
        candidate = (amplitude[i]>.3*amplitude[i].max()) & (amplitude[i]>4*noise)
        runs = np.split(np.flatnonzero(candidate), np.flatnonzero(np.diff(np.flatnonzero(candidate))>1)+1)
        run = max(runs, key=len)
        if len(run)<8:
            continue
        good[i, run] = True
        phase[i, run] = np.unwrap(np.angle(wave[i, run]))-q*z[run]
        # 单点最大值在实测噪声量级下可错开半个条纹周期，导致整周期高度跳变。
        # 用同一像素强信号连续包的去噪功率质心作粗坐标；不对空间高度作平滑。
        energy = np.maximum(amplitude[i, run]**2-2*noise**2, 0.)
        heights[i] = float(z[run]@energy/energy.sum())
    # 只用训练像素选时间支持；source基仅定义计算函数，不生成光强观测。
    d = z[None, :]-heights[:, None]
    # 低阶响应族与先前自由样条单列：避免强信号尾部没有训练支持却对留出像素外推。
    # 该族是模型限制，不证明真实复谱一定属于它，也不因留出高度选择阶数。
    source = np.stack([(d/3)**degree for degree in range(1, 6)], axis=-1)
    return {'phase': phase, 'weight': np.minimum(amplitude/noise, 40.)**2,
        'good': good & (abs(d)<3.), 'z': z, 'xy': xy, 'source': source,
        'q_rad_per_um': q, 'envelope_heights_um': heights}


def diagnose(raw: np.ndarray, step_um: float, xy: np.ndarray, train: np.ndarray,
             *, keep_internal: bool = False, z_override: np.ndarray | None = None) -> dict:
    """拟合仅用训练空间块；留出像素只在偶数帧拟合自身常相位，奇数帧评分。"""
    carrier = prepare(raw[train], step_um, xy[train], z_override=z_override)['q_rad_per_um']
    data = prepare(raw, step_um, xy, q_override=carrier, z_override=z_override)
    good = data['good']; phase = data['phase']; weight = data['weight']; z = data['z']
    active = good[train].sum(axis=0)>=max(8, int(.1*train.sum()))
    indices = np.flatnonzero(active)
    if len(indices)<8:
        raise ValueError('共同强信号时间支持不足')
    basis = np.zeros((len(z), len(indices)-2))
    basis[indices] = null_space(np.stack([np.ones(len(indices)), z[indices]-z[indices].mean()]))
    source = data['source']; t = np.broadcast_to(basis, (len(raw), *basis.shape))
    designs = {'nominal': np.zeros((*phase.shape, 0)), 'source': source,
        'time': t, 'source_time': np.concatenate([source, t], axis=2),
        'source_time_xy': np.concatenate([source, t, t*xy[:, None, :1], t*xy[:, None, 1:2]], axis=2)}
    evaluate = good & active[None, :]; even = np.arange(len(z))%2 == 0
    # 所有模型使用相同留出像素/奇数帧。常量拟合只用偶数帧，避免验证均值泄漏。
    held = ~train; validation = evaluate[held] & ~even[None, :]
    qualifying = (evaluate[held]&even[None, :]).sum(axis=1)>=4
    validation &= qualifying[:, None]
    rows = {}; internal = {}
    for label, design in designs.items():
        matrices = []; targets = []
        for i in np.flatnonzero(train):
            use = evaluate[i]
            if use.sum()<8:
                continue
            w = weight[i, use]; root = np.sqrt(w); x = design[i, use]; y = phase[i, use]
            x = x-np.average(x, axis=0, weights=w); y = y-np.average(y, weights=w)
            matrices.append(x*root[:, None]); targets.append(y*root)
        a = np.vstack(matrices); b = np.concatenate(targets)
        scale = np.linalg.norm(a, axis=0); usable = scale>1e-10
        if usable.any():
            scaled = a[:, usable]/scale[usable]
            co, _, rank, singular = np.linalg.lstsq(scaled, b, rcond=1e-7)
            coefficient = np.zeros(a.shape[1]); coefficient[usable] = co/scale[usable]
            prediction = np.einsum('pmk,k->pm', design[held], coefficient)
        else:
            coefficient = np.zeros(a.shape[1]); rank = 0; singular = np.zeros(0)
            prediction = np.zeros((held.sum(), len(z)))
        offsets = []
        for k, i in enumerate(np.flatnonzero(held)):
            use = evaluate[i]&even
            offsets.append(float(np.average(phase[i, use]-prediction[k, use], weights=weight[i, use]))
                           if use.sum()>=4 else 0.)
        residual = phase[held]-prediction-np.array(offsets)[:, None]
        v = residual[validation]; wv = weight[held][validation]
        row = {'validation_observations': len(v), 'validation_rms_rad': float(np.sqrt(np.mean(v*v))),
            'validation_weighted_MSE_rad2': float(np.average(v*v, weights=wv)),
            'training_weighted_MSE_rad2': float(np.mean((b-a@coefficient)**2)),
            'numerical_rank': int(rank), 'nonzero_columns': int(usable.sum()),
            'condition_retained': float(singular[0]/singular[rank-1]) if rank else None}
        if label in ('time', 'source_time', 'source_time_xy'):
            begin = 0 if label=='time' else source.shape[-1]
            temporal = basis@coefficient[begin:begin+basis.shape[1]]
            row['common_phase_rms_rad'] = float(np.std(temporal[active]))
            row['common_phase_equivalent_nominal_OPD_coordinate_rms_nm_not_mechanical_Z'] = float(np.std(temporal[active])/data['q_rad_per_um']*1000)
        rows[label] = row
        if keep_internal:
            internal[label] = {'coefficient': coefficient, 'design': design, 'time_basis': basis}
    result = {'models': rows, 'supported_frames': len(indices),
        'q_rad_per_um': data['q_rad_per_um'], 'training_pixels': int(train.sum()),
        'heldout_pixels': int(held.sum()), 'same_heldout_observations_all_models': True,
        'own_validation_envelope_and_even_frame_phase_offset_profiled': True,
        'nominal_carrier_training_pixels_only': True,
        'common_phase_is_not_calibrated_mechanical_motion': True,
        'source_time_xy_can_be_collinear': True, 'hilbert_noise_covariance_not_propagated': True,
        'phase_unwrapping_cycle_slips_certified_absent': False,
        'source_response_family': 'degree1..5 polynomial of d/3; fixed before v2 run; not calibrated spectrum'}
    if keep_internal:
        result['_internal'] = {'data': data, 'models': internal, 'evaluate': evaluate}
    return result
