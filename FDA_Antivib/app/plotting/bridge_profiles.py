"""主程序和 Origin 共用的频谱、收敛及留出诊断数据。"""

import numpy as np
from scipy.interpolate import PchipInterpolator

from .bridge_panels import Curve, Profile

WAVEFORM = "bridgev2_waveform_residual"
EXTENSION = "bridgev2_ends"
VALIDATION = "bridgev2_validation"
ADDITIONAL = {WAVEFORM: "公共干涉波形与残差频谱", EXTENSION: "首尾延拓与有效轨迹",
              VALIDATION: "参考块残差与留出对照"}


def _block(result, reference):
    wf = result.extras["bridgev2_waveforms"]
    row, col = wf["coordinates"][reference]+1
    active = np.zeros(wf["intensity"].shape[1], bool)
    active[wf["frames_used"]] = True
    return wf, active, f"R{row} C{col}"


def spectrum_profiles(result, reference):
    data = result.extras
    k, final = data["bridgev2_k_axis"], data["bridgev2_complex_spectrum"]
    amplitude = abs(final)
    # 保形插值只用于显示，每隔 8 点恰好为一个原始波数点；合成波形仍用原始复数。
    dense = np.interp(np.arange(8*(len(k)-1)+1)/8, np.arange(len(k)), k)
    lines = [Curve("最终幅值", dense, PchipInterpolator(k, amplitude)(dense))]
    if "bridgev2_initial_spectrum" in data:
        seed = abs(data["bridgev2_initial_spectrum"])
        lines.append(Curve("初始幅值", dense, PchipInterpolator(k, seed)(dense)))
    top = max(c.y.max() for c in lines)
    center = np.full(2, result.k0_value)
    lines.extend((Curve("K0", center, np.array([0., top*1.04])), Curve("离散谱点", k, amplitude)))
    yield Profile("公共复谱幅值", "单程轴向角波数", "公共复谱幅值", tuple(lines), "rad/μm")
    phase = np.full(len(k), np.nan)
    strong = amplitude >= .01*amplitude.max()
    for lo, hi in np.flatnonzero(np.diff(np.r_[False, strong, False])).reshape(-1, 2):
        phase[lo:hi] = np.unwrap(np.angle(final[lo:hi]))
    bounds = np.array([np.nanmin(phase), np.nanmax(phase)])
    yield Profile("公共复频谱相位", "单程轴向角波数", "公共复频谱相位",
                  (Curve("公共复频谱相位", k, phase), Curve("K0", center, bounds)), "rad/μm", "rad")
    wf, active, block = _block(result, reference)
    frames = np.arange(1, len(active)+1)
    raw = wf["intensity"][reference]
    predicted = np.where(active, wf["estimate"][reference], np.nan)
    lines = [Curve("观测灰度", frames, raw), Curve("拟合灰度", frames, predicted)]
    if "envelope" in wf:
        signal, dc = wf["envelope"][reference], wf["background"][reference]
        for sign, title in ((1, "包络上界"), (-1, "包络下界")):
            lines.append(Curve(title, frames, np.where(active, dc+sign*signal, np.nan)))
    yield Profile(f"干涉波形 {block}", "原始帧号", "灰度", tuple(lines), yunit="计数")
    yield Profile(f"拟合残差 {block}", "原始帧号", "灰度残差",
                  (Curve("观测灰度减拟合灰度", frames, raw-predicted),), yunit="计数")


def residual_spectrum(residual):
    """只取最长连续拟合区，避免拼接缺帧制造虚假频率。返回单边幅度。"""
    spans = np.flatnonzero(np.diff(np.r_[False, np.isfinite(residual), False])).reshape(-1, 2)
    if not len(spans):
        return np.array([]), np.array([])
    lo, hi = spans[np.argmax(spans[:, 1]-spans[:, 0])]
    values = residual[lo:hi]
    n = len(values)
    amplitude = abs(np.fft.rfft(values-values.mean()))/n
    amplitude[1:(n+1)//2] *= 2
    return np.fft.rfftfreq(n), amplitude


def waveform_profiles(result, reference):
    data = result.extras
    # 横轴以 nm 表示相对机械位移，反射式光程差为机械位移的两倍。
    k = data["bridgev2_k_axis"]
    # 一个完整的离散频谱合成周期，独立于所选参考块和当前波形显示范围。
    limit = 1000*np.pi/(2*np.median(np.diff(k)))
    u = np.linspace(-limit, limit, 1201)
    field = np.exp(2j * np.outer(u/1000, k))
    initial = field @ data["bridgev2_initial_spectrum"]
    final = field @ data["bridgev2_complex_spectrum"]
    # 将视图聚焦到主条纹包，工作表保留整个周期。
    envelope = np.maximum(abs(initial), abs(final))
    radius = min(limit, max(abs(u[envelope >= .05*envelope.max()]))*1.2)
    if radius <= 0:
        radius = limit
    yield Profile("公共干涉波形", "相对位移", "归一化灰度",
                  (Curve("初始公共波形", u, initial.real), Curve("最终公共波形", u, final.real),
                   Curve("包络上界", u, abs(final)), Curve("包络下界", u, -abs(final))), "nm",
                  x_range=(-radius, radius))
    wf, active, block = _block(result, reference)
    residual = np.where(active, wf["intensity"][reference]-wf["estimate"][reference], np.nan)
    frequency, amp = residual_spectrum(residual)
    if len(frequency) >= 2:
        yield Profile(f"残差频谱 {block}", "帧频率", "残差幅值",
                      (Curve("残差幅值", frequency, amp),), "周/帧", "计数")


def fit_runs(result):
    fit = result.extras["bridgev2_fit"]
    check = fit.get("orderCheck")
    if not check:
        return (("首次拟合", fit),)
    other = check["otherFit"]
    if check["accepted"]:
        return (("首次拟合", other), ("级次复核拟合", fit))
    return (("首次拟合", fit), ("未采用的复核拟合", other))


def convergence_profiles(title, fit):
    scale = fit["referenceSamples"]
    x = np.arange(len(fit["objective"]))
    reset = np.flatnonzero(fit["regularizerReset"] & (x > 0))
    lines = [Curve("灰度加权残差平方均值", x, fit["dataLoss"]/scale)]
    # 运动权重变化后目标值不可直接跨段连线，保留原始迭代坐标。
    for j, part in enumerate(np.split(x, reset), 1):
        value = np.full(len(x), np.nan)
        value[part] = fit["objective"][part]/scale
        lines.append(Curve(f"总目标第{j}段" if len(reset) else "总目标", x, value))
    yield Profile(f"联合优化目标（{title}）", "已接受更新次数", "每个灰度样本的目标值", tuple(lines))
    if len(x) < 2:
        return
    checks = [Curve(name, x[1:], (fit[key]/fit[limit])[:-1]) for name, key, limit in (
        ("目标相对下降", "relativeDropHistory", "relativeDropLimit"),
        ("最大归一化更新", "maxScaledUpdateHistory", "scaledUpdateLimit"),
        ("缩放梯度", "scaledGradientHistory", "gradientLimitHistory"))]
    checks.append(Curve("收敛阈值", x[1:], np.ones(len(x)-1)))
    yield Profile(f"收敛判据（{title}）", "已接受更新次数", "诊断量与阈值之比", tuple(checks),
                  log_y=all(np.all(c.y > 0) for c in checks))


def extension_profiles(result):
    data = result.extras
    valid = data["bridgev2_support"]
    ix = np.flatnonzero(valid)
    if not len(ix):
        return
    a, b = ix[0], ix[-1]
    f = np.arange(1, len(valid)+1)
    nominal = data["scan_positions_raw_um"]
    z = data["bridgev2_model_positions_um"]
    before, after = f <= a+1, f >= b+1
    tails = (before & (a > 0)) | (after & (b < len(valid)-1))
    # 两端各多画一个锚点以展示交界增量，内部空档不延拓，预测帧绝不进入有效步长列。
    position = (z-nominal)*1000
    steps = np.diff(z)*1000
    for title, label, x, measured, extended in (
        ("首尾延拓位置偏差", "相对名义位置", f, np.where(valid, position, np.nan),
         np.where(tails, position, np.nan)),
        ("首尾延拓相邻步长", "相邻步长", f[1:], data["scan_step_used_um"]*1000,
         np.where((f[1:] <= a+1) | (f[1:] > b+1), steps, np.nan))):
        curves = [Curve("有效估计", x, measured)]
        if np.any(np.isfinite(extended)):
            curves.append(Curve("首尾预测", x, extended))
        yield Profile(title, "原始帧号" if len(x) == len(f) else "原始帧号（后一帧）",
                      label, tuple(curves), yunit="nm")


def validation_profiles(result):
    data = result.extras
    def distribution(name, errors):
        x = np.linspace(0, 100, len(errors))
        return Curve(name, x, np.sort(errors))
    yield Profile("全部拟合参考块残差分布", "参考块百分位", "灰度残差均方根",
                  (distribution("全部参考块", data["bridgev2_reference_errors"]),), "%", "计数")
    val = data["bridgev2_validation"]
    if "rms" in val:
        names = ("固定名义步长", "估计统一步长", "逐帧估计位置")
        curves = tuple(distribution(label, values) for label, values in zip(names, val["rms"], strict=True))
        suffix = "" if all(val["converged"]) else "（含未收敛对照）"
        yield Profile("留出参考块残差分布"+suffix, "参考块百分位", "灰度残差均方根", curves, "%", "计数")
