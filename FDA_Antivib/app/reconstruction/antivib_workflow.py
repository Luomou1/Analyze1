"""各固定 Antivib 版本的主程序适配。"""
import numpy as np

from app.reconstruction.antivib_config import ANTIVIB_MODES, MAX_OBSERVATIONS
from app.reconstruction.antivib_runtime.adaptive import reconstruct
from app.reconstruction.antivib_runtime.source_spectrum import SOURCE_SHA256, measured_spectrum
from app.reconstruction.antivib_runtime.versions.v0_2_0.entry import compute
from app.reconstruction.gfda_1_config import Gfda1Config
from app.reconstruction.gfda_1_spectrum import reconstruct_windowed
from app.reconstruction.high2g import reconstruct_high2g
from app.reconstruction.lg_core.model import make_kernel


def spatial_sample(cube, stride):
    """仅按用户指定间隔取空间点；时间帧和原始计数均不改变。"""
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError('Antivib 空间采样间隔须为正整数。')
    sampled = np.asarray(cube)[::stride, ::stride, :]
    if min(sampled.shape[:2]) < 2 or np.prod(sampled.shape[:2]) < 16:
        raise ValueError('Antivib 空间采样后至少需要16个像素且每边不少于2点；请减小空间采样间隔。')
    if sampled.size > MAX_OBSERVATIONS:
        raise ValueError(f'Antivib 输入超过{MAX_OBSERVATIONS:,}个像素×帧的工作预算；请增大空间采样间隔。')
    return sampled


def analyze_antivib(cube, step_um, mode, start_um=0., maximum=4095.,
                    progress=None, common_k0=None, calibration_path=None):
    """冻结版本固定预设，不自动择优、不替换名称，也不伪造独立相位。"""
    if common_k0 is not None:
        raise ValueError('Antivib 使用实测光谱约束，不接受手动公共K0。')
    if calibration_path is not None:
        raise ValueError('Antivib 按本次计数恢复，不接受外部GFDA校正文件。')
    if maximum != 4095.:
        raise ValueError('Antivib 需要0..4095的Mono12已解码计数；不会自动缩放强度。')
    data = np.asarray(cube)
    if (data.ndim != 3 or min(data.shape[:2]) < 2 or np.prod(data.shape[:2]) < 16
            or data.shape[-1] < 16 or not np.isfinite(data).all()
            or data.min() < 0 or data.max() > 4095):
        raise ValueError('Antivib 需要有限0..4095 Mono12三维光强、至少16个像素和16帧。')
    if not np.isfinite([step_um, start_um]).all() or step_um <= 0:
        raise ValueError('Antivib 名义步长须为有限正数μm，扫描起点须为有限数。')
    spatial_sample(data, 1)  # 同一资源门限也保护直接调用引擎的入口。
    if progress:
        progress(2)
    wavelength, intensity = measured_spectrum()
    kernel = make_kernel(wavelength, intensity, count=8)
    yy, xx = np.indices(data.shape[:2])
    train = ((yy//4 + xx//4) % 2 == 0).ravel()
    raw = data.reshape(-1, data.shape[-1]).astype(float)
    old = reconstruct(raw, step_um, wavelength, intensity, train, kernel=kernel)
    if progress:
        progress(60)
    backend = 'gfda1_svd_high2g' if mode in {'antivib_as', 'antivib_as_v02'} else 'independent_time_domain'
    is_v02 = mode in {'antivib_v02', 'antivib_as_v02'}
    is_v03 = mode == 'antivib_v03'
    noise = {}
    if is_v02 or is_v03:
        if is_v03:
            from app.reconstruction.antivib_runtime.versions.v0_3_0.entry import compute as compute_response
            response = compute_response(data, step_um, train, kernel, old, start=start_um)
            final = response.reconstruction
        else:
            final = compute(data, step_um, train, kernel, old, kind='shot_backend_dc',
                            backend=backend, start=start_um)
        height, positions = final.height_um, final.positions_um
        coefficients, background = final.coefficients, final.background
        noise = {'antivib_noise_intercept': float(final.noise_intercept),
                 'antivib_noise_slope': float(final.noise_slope)}
        if is_v03:
            noise.update(antivib_response_calibrated=response.calibrated,
                         antivib_response_peak_change=response.peak_response_change,
                         antivib_response_outside_height_domain_count=response.outside_height_domain_count)
    else:
        positions = old.recovered.positions + start_um
        coefficients, background = old.coefficients, np.zeros(data.shape[-1])
        if backend == 'gfda1_svd_high2g':
            front, _ = reconstruct_windowed(data, old.recovered.positions, step_um,
                4095., 3, Gfda1Config(), sensor_cube=data)
            height = reconstruct_high2g(front)[0] + start_um
        else:
            valid = ((raw.max(axis=1) < 4095) & (raw.std(axis=1) > 80)
                     & (old.recovered.heights > .5)
                     & (old.recovered.heights < (data.shape[-1]-1)*step_um-.5))
            height = np.where(valid, old.recovered.heights, np.nan).reshape(data.shape[:2]) + start_um
    nominal = np.arange(data.shape[-1])*step_um + start_um
    missing = np.full(height.shape, np.nan)
    result = {
        'h': missing, 'h_prime': height*1000, 'heightMap': missing,
        'heightMap_prime': height*1000, 'phi0': missing.copy(), 'valid_mask': np.isfinite(height),
        # 此算法没有一个被估计的公共K0；NaN比用光谱中心冒充估计值更准确。
        'k0_value': np.nan, 'automatic_k0_value': np.nan, 'k0_source': 'source_model',
        'k0_index': -1, 'fft_length': data.shape[-1], 'analysis_method': mode, 'analysis_mode': mode,
        'height_role': '无独立粗高度输出', 'phase_role': '无独立像素相位输出',
        'implementation_scope': 'Antivib冻结预设；完整时间帧；空间间隔由用户显式选择',
        'antivib_name': ANTIVIB_MODES[mode], 'antivib_version': '0.3.0' if is_v03 else ('0.2.0' if is_v02 else '0.1.0'),
        'antivib_backend': backend, 'antivib_frame_count': data.shape[-1],
        'antivib_start_um': float(start_um), 'antivib_nominal_step_um': float(step_um),
        'antivib_source_sha256': SOURCE_SHA256, 'antivib_source_coefficients': coefficients,
        'antivib_background': background, 'antivib_spatial_stride': 1,
        'antivib_source_shape': data.shape, **noise,
        'scan_positions_raw_um': nominal, 'scan_positions_used_um': positions,
        'scan_positions_estimated_raw_um': positions,
        'scan_position_correction_um': positions-nominal,
        'scan_step_raw_um': np.diff(nominal), 'scan_step_used_um': np.diff(positions),
        'scan_step_reversal_mask': np.diff(positions) <= 0,
    }
    if progress:
        progress(100)
    return result
