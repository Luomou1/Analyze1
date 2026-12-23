"""从当前结果的曲线取数，保留参考块、工况、真值对齐和迭代坐标。"""
import numpy as np
from matplotlib.figure import Figure

from app.plotting.bridge_diagnostics import plot_convergence, plot_spectrum_waveform, plot_trajectories
from app.plotting.bridge_panels import PANEL_LABELS, Curve, Profile, panel_profiles


def _curve(line, name):
    return Curve(name, np.array(line.get_xdata(), dtype=float), np.array(line.get_ydata(), dtype=float))


def _line_data(ax):
    # 排除按画布比例绘制的零线、阈值和参考线，避免将 0、1 误读为帧号。
    return [line for line in ax.lines if line.get_transform() is ax.transData]


def _scan_profile(axes):
    curves = []
    for offset, name in enumerate(("名义扫描路线", "估计扫描路线")):
        parts = axes.lines[offset::2]
        if not parts:
            raise ValueError("当前结果没有可导出的扫描路线。")
        # 区间之间插入缺失行，防止 Origin 跨空白区域连线。
        x = np.concatenate([np.r_[p.get_xdata(), np.nan] for p in parts])[:-1]
        y = np.concatenate([np.r_[p.get_ydata(), np.nan] for p in parts])[:-1]
        curves.append(Curve(name, x, y))
    return Profile("扫描路线对比", "原始帧号", "累计位置", tuple(curves), yunit="nm")


def _spectrum_profiles(result, reference):
    fig = Figure()
    plot_spectrum_waveform(fig, result, reference)
    amp, phase, wave, residual = fig.axes
    location = result.extras["bridgev2_waveforms"]["coordinates"][reference] + 1
    block = f"R{location[0]} C{location[1]}"
    for axis, name, unit in ((amp, "公共复谱幅值", ""), (phase, "展开相位", "rad")):
        signal = _curve(_line_data(axis)[0], name)
        k0 = Curve("K0", np.full(2, result.k0_value), np.asarray(axis.get_ylim()))
        yield Profile(name, "单程轴向角波数", name, (signal, k0), "rad/μm", unit)
    names = ("观测灰度", "拟合灰度", "包络上界", "包络下界")
    curves = tuple(_curve(line, name) for line, name in zip(_line_data(wave), names))
    yield Profile(f"干涉波形 {block}", "原始帧号", "灰度", curves, yunit="计数")
    diff = _curve(_line_data(residual)[0], "观测灰度减拟合灰度")
    yield Profile(f"拟合残差 {block}", "原始帧号", "灰度残差", (diff,), yunit="计数")


def trajectory_profiles(traces):
    fig = Figure()
    plot_trajectories(fig, traces)
    profiles = []
    for i, trace in enumerate(traces):
        position, step = fig.axes[2*i:2*i+2]
        values = tuple(_curve(line, line.get_label()) for line in _line_data(position))
        profiles.append(Profile(f"扫描位置偏差 {trace.label}", "原始帧号", "相对名义位置", values, yunit="nm"))
        name = "步长误差" if trace.truth_nm is not None else "步长偏差"
        delta = _line_data(step)[0]
        profiles.append(Profile(f"{name} {trace.label}", "原始帧号（后一帧）", name,
                                (_curve(delta, delta.get_label()),), yunit="nm"))
    return profiles


def _convergence_profiles(result):
    fig = Figure()
    plot_convergence(fig, result)
    objective, criteria = fig.axes
    data, *segments = _line_data(objective)
    # 运动权重更新前后的总目标分列，数值仍对应原来的更新次数。
    x = np.asarray(data.get_xdata(), dtype=float)
    curves = [_curve(data, "灰度加权残差平方均值")]
    for i, part in enumerate(segments, 1):
        value = np.full_like(x, np.nan)
        value[np.asarray(part.get_xdata(), dtype=int)] = part.get_ydata()
        name = "总目标" if len(segments) == 1 else f"总目标第{i}段"
        curves.append(Curve(name, x, value))
    suffix = "（级次复核后）" if result.extras["bridgev2_fit"].get("orderCheck", {}).get("accepted") else ""
    yield Profile("联合优化目标" + suffix, "已接受更新次数", "每个灰度样本的目标值", tuple(curves))
    checks = [_curve(line, line.get_label()) for line in _line_data(criteria)]
    checks.append(Curve("收敛阈值", x[1:], np.ones(len(x)-1)))
    yield Profile("收敛判据" + suffix, "已接受更新次数", "诊断量与阈值之比", tuple(checks))


def collect_profiles(route_axes, *, result=None, options=None):
    """一次手动导出一个工程，重心版同时包含当前参考块和全部选中工况。"""
    profiles = [_scan_profile(route_axes)]
    if result is not None and result.extras.get("bridgev2_backend") == "python":
        profiles.extend(_spectrum_profiles(result, options["reference"]))
        profiles.extend(trajectory_profiles(options["traces"]))
        profiles.extend(_convergence_profiles(result))
        for kind in PANEL_LABELS:
            profiles.extend(panel_profiles(result, kind))
    return profiles
