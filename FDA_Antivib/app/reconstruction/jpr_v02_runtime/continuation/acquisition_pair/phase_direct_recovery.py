"""全扫描共同相位与固有响应剖面后直接恢复高度；实验原型，无创新声明。"""
from __future__ import annotations
import numpy as np
from phase_error_diagnostics import diagnose, prepare


def recover(raw: np.ndarray, step_um: float, shape: tuple[int, int],
            reference_pixels: int = 512, *, keep_internal: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """每像素独立相位截距+包络解周期；不读取基线高度、已知平面或空间平滑。"""
    y, x = np.indices(shape); p, m = raw.shape
    if p != x.size or m < 16:
        raise ValueError('需要对应空间形状的完整扫描强度')
    selected = np.linspace(0, p-1, min(reference_pixels, p)).astype(int)
    xy = np.column_stack([x.ravel()/(shape[1]-1)*2-1, y.ravel()/(shape[0]-1)*2-1])
    side = ((4*y//shape[0]+4*x//shape[1])%2 == 0).ravel()
    result = diagnose(raw[selected], step_um, xy[selected], side[selected], keep_internal=True)
    internal = result.pop('_internal'); fitted = internal['models']['source_time']
    co = fitted['coefficient']; basis = fitted['time_basis']
    temporal = basis@co[5:]; q = result['q_rad_per_um']
    data = prepare(raw, step_um, xy, q_override=q)
    # 只在公共拟合有支持的原始帧使用共同相位；其他帧不假定已测得运动。
    active = np.any(internal['evaluate'][side[selected]], axis=0)
    good = data['good'] & active[None, :]
    source = np.einsum('pmk,k->pm', data['source'], co[:5])
    corrected = data['phase']-source-temporal
    weight = np.where(good, data['weight'], 0.)
    total = weight.sum(axis=1)
    phase_offset = np.divide((weight*corrected).sum(axis=1), total, out=np.zeros(p), where=total>0)
    initial = data['envelope_heights_um']; period = 2*np.pi/q
    modulo_height = -phase_offset/q
    # 未标定反射常相位会让所有模高度相对包络偏近半周期。只由训练像素的包络
    # 圆均值选整体原点，避免不同像素被同一任意常相位推到相反整周期分支。
    gauge_pixels = selected[side[selected] & (good[selected].sum(axis=1)>=8)]
    gauge = float(np.angle(np.exp(1j*q*(initial[gauge_pixels]-modulo_height[gauge_pixels])).sum())/q)
    modulo_height = modulo_height+gauge
    turns = np.round((initial-modulo_height)/period)
    height = modulo_height+turns*period
    distance = abs(height-initial)
    valid = (good.sum(axis=1)>=8) & (total>0) & np.isfinite(height) & ~np.any(raw>=4092, axis=1)
    # 该边界只是包络分支邻近诊断，不把它冒充经校准的分支置信度。
    near_boundary = distance > .45*period
    residual = corrected-phase_offset[:, None]
    diagnostic = {
        'global_diagnostic': result, 'q_rad_per_um': q,
        'reference_pixels': len(selected), 'global_parameter_training_pixels': int(side[selected].sum()),
        'local_window_used': False, 'high2g_used': False, 'spatial_height_smoothing': False,
        'full_original_frame_count': m, 'branch_near_half_period_pixels': int((near_boundary&valid).sum()),
        'phase_residual_rms_rad': float(np.sqrt(np.sum(weight*residual**2)/max(weight.sum(), 1e-20))),
        'global_phase_is_not_identified_as_mechanical_z': True,
        'constant_phase_origin_from_training_envelope_circular_mean_um': gauge,
        'branch_qualification_calibrated': False, 'raw_count_likelihood_used': False,
        'formal_lg_passed': False, 'innovation_proven': False}
    if keep_internal:
        diagnostic['_internal'] = {'source_coefficients': co[:5], 'temporal_phase': temporal,
            'gauge': gauge, 'q': q, 'envelope_heights': initial,
            'weight': weight, 'training_pixels': selected[side[selected]], 'phase_data': data}
    return np.where(valid, height, np.nan), valid, diagnostic
