"""调用两种 BridgeV2 MATLAB 内核，并按各自的定标定义返回公共 K0。"""
from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat, savemat

from app.reconstruction.bridge_config import BRIDGE_MODES, CENTROID
from app.runtime_paths import resource_path

# 子进程只执行固定脚本。用户路径和数值均不拼入 MATLAB 代码。
_BATCH = """try
    workDir=getenv('FDA_BRIDGEV2_WORK');
    cfg=load(fullfile(workDir,'request.mat'));
    fid=fopen(fullfile(workDir,'counts.bin'),'r','ieee-le');
    assert(fid>=0,'bridgev2:Read','Cannot open intensity data.');
    [data,count]=fread(fid,prod(cfg.dims),'*single');
    fclose(fid);
    assert(count==prod(cfg.dims),'bridgev2:Read','Incomplete intensity data.');
    % NumPy 按行存储，最内层是帧。恢复为 MATLAB 的行、列、帧。
    cube=permute(reshape(data,fliplr(cfg.dims)),[3,2,1]);
    clear data
    if cfg.useCentroid
        [h,z,d]=v8_3_1_bridgev2_centroid(cube,cfg.stepNm,cfg.k0,cfg.intensityMode);
    else
        [h,z,d]=v8_3_1_bridgev2_peak(cube,cfg.stepNm,cfg.k0,cfg.intensityMode);
    end
    save(fullfile(workDir,'answer.mat'),'h','z','d','-v6');
catch err
    fid=fopen(fullfile(workDir,'error.txt'),'w','n','UTF-8');
    if fid>=0, fprintf(fid,'%s %s',err.identifier,err.message); fclose(fid); end
    rethrow(err)
end
"""


def _kernel_path(mode) -> Path:
    if mode not in BRIDGE_MODES:
        raise ValueError(f"未知 Bridge 工作流 {mode}")
    kernel = mode + ".m"
    if getattr(sys, "frozen", False):
        return resource_path("assets/" + kernel)
    return Path(__file__).resolve().parents[3] / "探索" / kernel


def _run_matlab(data, step_um, k0, maximum, mode):
    matlab = shutil.which("matlab")
    if not matlab:
        raise RuntimeError("BridgeV2 需要本机 MATLAB，请确认命令行可运行 matlab -batch。")
    kernel = _kernel_path(mode)
    if not kernel.is_file():
        raise FileNotFoundError(f"缺少 BridgeV2 核心文件 {kernel}")
    with TemporaryDirectory(prefix="fda_bridgev2_") as folder:
        root = Path(folder)
        shutil.copyfile(kernel, root / kernel.name)
        (root / "bridgev2_batch.m").write_text(_BATCH, encoding="utf-8")
        savemat(root / "request.mat", {
            "dims": np.asarray(data.shape, dtype=np.float64),
            "stepNm": float(step_um) * 1000.0,
            "k0": k0,
            "useCentroid": mode == CENTROID,
            "intensityMode": "counts12" if maximum == 4095 else "counts8",
        })
        data.astype("<f4", copy=False).tofile(root / "counts.bin")
        # Windows 下 MATLAB 辅助进程可能比批处理存活更久。工作目录固定在程序目录，
        # 只通过子进程环境传输临时路径，避免辅助进程锁住本次数据目录。
        completed = subprocess.run(
            [matlab, "-batch", "addpath(getenv('FDA_BRIDGEV2_WORK'),'-begin'); bridgev2_batch"],
            cwd=Path(matlab).parent, env=dict(os.environ, FDA_BRIDGEV2_WORK=str(root)),
            capture_output=True, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode or not (root / "answer.mat").is_file():
            error = root / "error.txt"
            message = (error.read_text(encoding="utf-8") if error.is_file()
                       else (completed.stderr or completed.stdout).decode(errors="replace")[-1200:])
            raise RuntimeError(f"{BRIDGE_MODES[mode]} 运行失败（MATLAB 退出码 {completed.returncode}）{message}")
        return loadmat(root / "answer.mat", simplify_cells=True)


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
        # 与传给 MATLAB 的 single 输入一致。每一块先去直流，再以双精度累加功率。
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
    result = _run_matlab(data, step_um, k0, maximum, mode)
    d = result["d"]
    if d["algorithm"] != mode.replace("_", "-") or int(d["gaugePower"]) != (2 if mode == CENTROID else 16):
        raise RuntimeError("BridgeV2 返回的算法标识或光谱约束与所选模式不一致。")
    h = np.asarray(result["h"], dtype=float) + 1000 * start_um
    n = data.shape[-1]
    support = np.asarray(d["observed"], dtype=bool)
    edges = np.asarray(d["stepObserved"], dtype=bool)
    if h.shape != data.shape[:2] or support.shape != (n,) or edges.shape != (n-1,):
        raise ValueError("BridgeV2 返回的高度或扫描轨迹尺寸与输入不一致。")
    if not np.any(np.isfinite(h)):
        raise ValueError("BridgeV2 无有效高度，请检查曝光、条纹和采样设置。")
    # MATLAB 的 z 以信息最强帧为零点。恢复到与像素高度一致的参考系，暗区保留 NaN。
    position = start_um + (result["z"] + d["modelOriginNm"]) / 1000
    nominal = start_um + np.arange(n) * step_um
    k_axis = 500 * np.asarray(d["spectralQradPerNm"], dtype=float)
    actual = float(d["commonK0RadPerUm"])
    empty = np.broadcast_to(np.float32(np.nan), h.shape)
    if progress:
        progress(100)
    return dict(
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


def smoke_test(mode) -> bool:
    """在分发环境验证 MATLAB 启动、矩阵轴序、两种 K0 模式及返回单位。"""
    y, x, t = np.ogrid[:40, :48, :121]
    height = 3000 + 6*y - 2*x
    delta = 50*t - height
    signal = 1100*np.exp(-0.5*(delta/455)**2)*np.cos(4*np.pi/570*delta + 0.3)
    cube = np.rint(2048 + signal + np.random.default_rng(72).normal(0, 10, signal.shape))
    automatic = analyze_bridgev2(cube, 0.05, 0, 4095, None, mode=mode)
    manual = analyze_bridgev2(cube, 0.05, 0, 4095, automatic["k0_value"], mode=mode)
    return bool(
        automatic["k0_source"] == "automatic" and manual["k0_source"] == "manual"
        and np.std(automatic["h_prime"]-height[:, :, 0]) < 5
        and np.allclose(automatic["h_prime"], manual["h_prime"], atol=1e-5, rtol=0)
    )
