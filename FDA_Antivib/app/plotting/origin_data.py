"""从当前结果的曲线取数，保留参考块、工况、真值对齐和迭代坐标。"""
import numpy as np
from matplotlib.figure import Figure

from app.plotting.bridge_diagnostics import plot_trajectories
from app.plotting.bridge_panels import PANEL_LABELS, Curve, Profile, panel_profiles
from app.plotting.bridge_profiles import (
    convergence_profiles, extension_profiles, fit_runs, spectrum_profiles,
    validation_profiles, waveform_profiles,
)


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


def trajectory_profiles(traces):
    fig = Figure()
    plot_trajectories(fig, traces)
    profiles = []
    for i, trace in enumerate(traces):
        position, step = fig.axes[2*i:2*i+2]
        values = tuple(_curve(line, line.get_label()) for line in _line_data(position))
        profiles.append(Profile(f"扫描位置偏差 {trace.label}", "原始帧号", "相对名义位置", values, yunit="nm"))
        name = "步长误差" if trace.truth_nm is not None else "步长偏差"
        delta = tuple(_curve(line, line.get_label()) for line in _line_data(step))
        profiles.append(Profile(f"{name} {trace.label}", "原始帧号（后一帧）", name,
                                delta, yunit="nm"))
    return profiles


def collect_profiles(route_axes, *, result=None, options=None):
    """一次手动导出一个工程，重心版同时包含当前参考块和全部选中工况。"""
    profiles = [_scan_profile(route_axes)]
    if result is not None and result.extras.get("bridgev2_backend") == "python":
        reference = options["reference"]
        profiles.extend(spectrum_profiles(result, reference))
        profiles.extend(trajectory_profiles(options["traces"]))
        runs = fit_runs(result)
        profiles.extend(convergence_profiles(*runs[0]))
        for kind in PANEL_LABELS:
            profiles.extend(panel_profiles(result, kind))
        profiles.extend(waveform_profiles(result, reference))
        profiles.extend(extension_profiles(result))
        for run in runs[1:]:
            profiles.extend(convergence_profiles(*run))
        profiles.extend(validation_profiles(result))
    return profiles
