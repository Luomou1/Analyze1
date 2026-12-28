"""重心版在 Python 进程内估计 K0、扫描轨迹、公共复谱和高度。"""
import numpy as np

from app.reconstruction.bridge_config import ARMA_ORDERS, BRIDGE_MODES, CENTROID, CENTROID_MODES, PEAK
from app.reconstruction.bridge_peak import run_peak_matlab as _run_matlab


def _validated_data(cube, step_um, maximum):
    data = np.asarray(cube)
    if data.ndim != 3 or any(size < lower for size, lower in zip(data.shape, (32, 12, 24))):
        raise ValueError("BridgeV2 至少需要 32 行、12 列、24 帧。")
    if not (np.isfinite(step_um) and step_um > 0):
        raise ValueError("请检查扫描步长，应为有限正数。")
    if maximum not in (255, 4095) or not (np.min(data) >= 0 and np.max(data) <= maximum):
        raise ValueError("BridgeV2 需要解码后的 8 位或 Mono12 计数，请检查强度模式。")
    return data


def preview_centroid(cube, step_um, maximum, progress=None):
    """复现 fftCentroidCommonQ。定标按功率加权，频谱图沿用幅值纵轴。"""
    data = _validated_data(cube, step_um, maximum)
    n = data.shape[-1]
    pixels = data.reshape(-1, n)
    bins = np.arange(2, n // 2)
    total = np.zeros(bins.size)
    count = 0
    threshold = 16 * (7 * maximum / 100) ** 2
    block_size = 2048
    for first in range(0, len(pixels), block_size):
        # 与原始 single 计数精度一致。每一块先去直流，再以双精度累加功率。
        block = pixels[first:first+block_size].astype(np.float32, copy=False).astype(float)
        ac = block - block.mean(axis=1, keepdims=True)
        power = np.abs(np.fft.rfft(ac, axis=1)[:, 2:n//2])**2
        peak = power.argmax(axis=1)
        valid = ((peak > 0) & (peak < bins.size-1) & (power.max(axis=1) > threshold)
                 & (block.max(axis=1) < maximum))
        total += power[valid].sum(axis=0)
        count += int(valid.sum())
        if progress:
            progress(int(100 * (first + len(block)) / len(pixels)))
    if not count:
        raise ValueError("没有有效像素，无法计算功率谱重心 K0。")
    mean_power = total / count
    # 最低 40% 频点的中位数估计底噪。只沿最高峰向两侧连续扩展，排除分离边带。
    floor = np.median(np.sort(mean_power)[:max(3, int(.4 * bins.size))])
    clean = np.maximum(mean_power - floor, 0)
    peak = int(clean.argmax())
    if clean[peak] <= 0:
        raise ValueError("扣除底噪后没有可用的功率谱。")
    cutoff = .005 * clean[peak]
    left = right = peak
    while left > 0 and clean[left-1] > cutoff:
        left -= 1
    while right + 1 < bins.size and clean[right+1] > cutoff:
        right += 1
    band = slice(left, right+1)
    carrier = float(np.average(bins[band], weights=clean[band]))
    k_axis = bins * np.pi / (n * step_um)
    k0 = carrier * np.pi / (n * step_um)
    amplitude = 2 * np.sqrt(clean) / n
    value = float(np.interp(k0, k_axis, amplitude))
    return dict(analysis_method=CENTROID, k_axis=k_axis, spectrum=amplitude, k0_value=k0,
                peak_index=int(np.argmin(abs(k_axis-k0))), peak_value=value, peak_prominence=value,
                candidate_count=count, fft_length=n, window_name='矩形窗', zero_padding_mode='none')


def analyze_bridgev2(cube, step_um, start_um, maximum, common_k0, progress=None, *, mode):
    data = _validated_data(cube, step_um, maximum)
    if not np.isfinite(start_um):
        raise ValueError("请检查扫描起点。")
    k0 = 0.0 if common_k0 is None else float(common_k0)
    if not 0 <= k0 < np.pi / (2 * step_um):
        raise ValueError("K0 必须为 0 或低于采样上限 π/(2×步长) 的有限正数。")
    if progress:
        progress(5)
    if mode in CENTROID_MODES:
        from app.reconstruction.bridge_centroid import reconstruct

        automatic = k0 == 0
        valid_pixels = None
        if automatic:
            preview_progress = (lambda value: progress(5 + 15 * value // 100)) if progress else None
            preview = preview_centroid(data, step_um, maximum, preview_progress)
            k0, valid_pixels = preview["k0_value"], preview["candidate_count"]
        result = reconstruct(data, step_um, k0, maximum, "automatic" if automatic else "manual",
                             valid_pixels, progress, mode=mode)
    elif mode == PEAK:
        result = _run_matlab(data, step_um, k0, maximum, mode)
    else:
        raise ValueError(f"未知重建模式：{mode}")
    d = result["d"]
    if d["algorithm"] != mode.replace("_", "-") or int(d["gaugePower"]) != (2 if mode in CENTROID_MODES else 16):
        raise RuntimeError("BridgeV2 返回的算法标识或光谱约束与所选模式不一致。")
    h = np.asarray(result["h"], dtype=float) + 1000 * start_um
    n = data.shape[-1]
    support = np.asarray(d["observed"], dtype=bool)
    edges = np.asarray(d["stepObserved"], dtype=bool)
    if h.shape != data.shape[:2] or support.shape != (n,) or edges.shape != (n-1,):
        raise ValueError("BridgeV2 返回的高度或扫描轨迹尺寸与输入不一致。")
    if not np.any(np.isfinite(h)):
        raise ValueError("BridgeV2 无有效高度，请检查曝光、条纹和采样设置。")
    # z 以信息最强帧为零点。恢复到与像素高度一致的参考系，暗区保留 NaN。
    position = start_um + (result["z"] + d["modelOriginNm"]) / 1000
    nominal = start_um + np.arange(n) * step_um
    k_axis = 500 * np.asarray(d["spectralQradPerNm"], dtype=float)
    actual = float(d["commonK0RadPerUm"])
    empty = np.broadcast_to(np.float32(np.nan), h.shape)
    if progress:
        progress(100)
    payload = dict(
        analysis_method=mode, h_prime=h, heightMap_prime=h, h=empty, heightMap=empty,
        phi0=empty, phi0_map=empty, height_role=BRIDGE_MODES[mode] + " 原生高度",
        bridgev2_algorithm=d["algorithm"], bridgev2_gauge_power=int(d["gaugePower"]),
        k0_value=actual, k0_source=d["k0Source"], k0_index=int(np.argmin(abs(k_axis - actual))),
        frame_count=n, nominal_step_um=step_um, scan_positions_raw_um=nominal,
        scan_positions_used_um=position, scan_position_correction_um=position - nominal,
        scan_step_used_um=np.asarray(d["stepNm"]) / 1000,
        bridgev2_support=support, bridgev2_step_support=edges,
        bridgev2_k_axis=k_axis, bridgev2_spectrum=np.abs(d["spectrum"]),
        bridgev2_converged=bool(d["converged"]), bridgev2_termination=d["termination"],
        bridgev2_iterations=int(d["iterations"]), bridgev2_bridged=bool(d["bridge"]["applied"]),
        bridgev2_saturated=int(d["saturatedPixels"]), bridgev2_sigma_nm=float(d["fit"]["innovationSigmaNm"]),
    )
    if mode in CENTROID_MODES:
        payload.update(
            bridgev2_backend="python",
            bridgev2_initial_spectrum=d["initialSpectrum"],
            bridgev2_initial_positions_um=start_um + d["initialModelPositionNm"] / 1000,
            bridgev2_reference_errors=d["referenceErrors"],
            bridgev2_validation=d["validation"],
            bridgev2_complex_spectrum=np.asarray(d["spectrum"], dtype=complex),
            bridgev2_model_positions_um=start_um + (d["modelPositionNm"] + d["modelOriginNm"]) / 1000,
            bridgev2_waveforms=d["waveforms"],
            bridgev2_envelope=d["envelope"],
            bridgev2_alignment=d["alignment"],
            bridgev2_position_std_nm=d["positionStdNm"],
            bridgev2_step_std_nm=d["stepStdNm"],
            bridgev2_fit=d["fit"],
            bridgev2_islands=d["bridge"]["cores"],
        )
    return payload


def smoke_test(mode) -> bool:
    """在分发环境验证矩阵轴序、两种 K0 模式及返回单位。"""
    y, x, t = np.ogrid[:40, :48, :121]
    height = 3000 + 6*y - 2*x
    delta = 50*t - height
    signal = 1100*np.exp(-0.5*(delta/455)**2)*np.cos(4*np.pi/570*delta + 0.3)
    cube = np.rint(2048 + signal + np.random.default_rng(72).normal(0, 10, signal.shape))
    automatic = analyze_bridgev2(cube, 0.05, 0, 4095, None, mode=mode)
    manual = analyze_bridgev2(cube, 0.05, 0, 4095, automatic["k0_value"], mode=mode)
    passed = bool(
        automatic["k0_source"] == "automatic" and manual["k0_source"] == "manual"
        and np.std(automatic["h_prime"]-height[:, :, 0]) < 5
        and np.allclose(automatic["h_prime"], manual["h_prime"], atol=1e-5, rtol=0)
    )
    if passed and mode in ARMA_ORDERS:
        # 在安装包内实际走过分离波包路径，检测漏打包和模型选择错误。
        t = np.arange(171)
        delay = 50*t + 8*np.sin(2*np.pi*.31*t) - (1900 + 2*y - 2*x + 4650*(x >= 24))
        signal = 1050*np.exp(-.5*(delay/430)**2)*np.cos(4*np.pi/570*delay+.3)
        split = np.rint(2048+signal+np.random.default_rng(76).normal(0, 7, signal.shape))
        linked = analyze_bridgev2(split, .05, 0, 4095, 2*np.pi/.57, mode=mode)
        pred = linked["bridgev2_fit"]["gapPrediction"]
        if not pred or pred["model"] != f"ARMA({ARMA_ORDERS[mode]},1)" or not linked["bridgev2_converged"]:
            return False
        a, b = linked["bridgev2_islands"]
        if pred["ranges"] != [(a[-1]+1, b[0]+1)] or linked["bridgev2_step_support"][a[-1]:b[0]].any():
            return False
    if passed and mode in CENTROID_MODES:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from app.core.result_model import AnalysisResult
        from app.gui.mpl_font import configure_matplotlib_fonts
        from app.plotting.bridge_diagnostics import FIGURE_LABELS, draw_bridge_figure

        configure_matplotlib_fonts()
        result = AnalysisResult.from_mapping(automatic)
        figure = Figure(figsize=(9, 6), layout="constrained")
        canvas = FigureCanvasAgg(figure)
        for key in FIGURE_LABELS:
            draw_bridge_figure(figure, key, result)
            canvas.draw()
            if not all(ax.has_data() for ax in figure.axes):
                return False
    return passed
