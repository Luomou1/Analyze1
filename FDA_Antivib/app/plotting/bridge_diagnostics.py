"""BridgeV2 重心版的谱、轨迹与联合优化诊断图。"""

from dataclasses import dataclass, replace
from textwrap import wrap

import numpy as np
from matplotlib.ticker import MaxNLocator
from app.plotting.bridge_panels import (
    ALIGNMENT, ENVELOPE, ORDER, PANEL_LABELS, UPDATES, panel_profiles,
)

SPECTRUM = "bridgev2_spectrum_waveform"
TRAJECTORY = "bridgev2_trajectory"
CONVERGENCE = "bridgev2_convergence"
FIGURE_LABELS = {
    SPECTRUM: "公共复频谱与干涉波形估计",
    TRAJECTORY: "不同振动条件下的扫描轨迹恢复",
    CONVERGENCE: "联合优化收敛过程",
    **PANEL_LABELS,
}
_COLORS = ("#17679B", "#AE4924", "#007F67")
_MUTED = "#606D76"
_STOP_REASONS = {
    "converged": "已收敛",
    "iteration limit": "达到迭代上限",
    "local stagnation": "局部更新停滞",
    "insufficient information": "可用信息不足",
}


def _axes(figure, rows, columns=1, sharex=False):
    figure.clear()
    return figure.subplots(rows, columns, sharex=sharex)


def _style(axes):
    for ax in np.ravel(axes):
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.grid(axis="y", alpha=.20)


def _legend(ax, columns=1):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), borderaxespad=0,
              ncols=columns, fontsize=9, frameon=False, columnspacing=1.15, handletextpad=.45)


@dataclass(frozen=True)
class Trajectory:
    label: str
    nominal_nm: np.ndarray
    observed_nm: np.ndarray
    modeled_nm: np.ndarray
    intervals_nm: np.ndarray
    truth_nm: np.ndarray | None = None
    effective: np.ndarray | None = None

    @classmethod
    def from_result(cls, result, label):
        values = result.extras
        nominal = np.asarray(values["scan_positions_raw_um"]) * 1000
        origin = nominal[0]
        return cls(label, nominal - origin,
                   1000 * np.asarray(values["scan_positions_used_um"]) - origin,
                   1000 * np.asarray(values["bridgev2_model_positions_um"]) - origin,
                   1000 * np.asarray(values["scan_step_used_um"]))

    def with_truth(self, data, effective=None):
        truth = np.asarray(data, dtype=float)
        if truth.shape != self.nominal_nm.shape or not np.isfinite(truth).all():
            raise ValueError(f"仿真真值应为 {len(self.nominal_nm)} 个按原帧排列的有限位置（nm）。")
        if effective is not None:
            effective = np.asarray(effective)
            if effective.shape != truth.shape or not np.isin(effective, (0, 1)).all():
                raise ValueError("第二列为仿真有效帧标记，每帧取 0 或 1。")
            effective = effective.astype(bool)
            if not np.any(effective & np.isfinite(self.observed_nm)):
                raise ValueError("仿真有效区与本轮有观测支持的帧没有交集。")
        return replace(self, truth_nm=truth - truth[0], effective=effective)


def plot_spectrum_waveform(figure, result, reference=0):
    extra = result.extras
    k = extra["bridgev2_k_axis"]
    spectral_values = extra["bridgev2_complex_spectrum"]
    amplitude = np.abs(spectral_values)
    phase = np.full(amplitude.shape, np.nan)
    # 接近零幅值的相位没有判读价值，每段有效谱独立展开。
    strong = amplitude >= .01 * amplitude.max()
    blocks = np.flatnonzero(np.diff(np.r_[False, strong, False])).reshape(-1, 2)
    for lo, hi in blocks:
        phase[lo:hi] = np.unwrap(np.angle(spectral_values[lo:hi]))
    waveforms = extra["bridgev2_waveforms"]
    row, column = waveforms["coordinates"][reference] + 1
    raw = waveforms["intensity"][reference]
    predicted = waveforms["estimate"][reference]
    used = waveforms["frames_used"]
    frame = np.arange(1, len(raw)+1)
    (amp_ax, phase_ax), (wave_ax, res_ax) = _axes(figure, 2, 2)
    amp_ax.plot(k, amplitude, color=_COLORS[0], lw=1.65)
    phase_ax.plot(k, phase, color=_COLORS[1], lw=1.5, label="幅值 ≥ 峰值的 1%")
    for ax in (amp_ax, phase_ax):
        ax.axvline(result.k0_value, color=_MUTED, linestyle="--", lw=1, label=f"$K_0$ = {result.k0_value:.5f}")
        ax.set_xlabel("单程轴向角波数 k（rad/μm）")
        ax.set_xlim(k.min(), k.max())
    _legend(amp_ax)
    phase_ax.legend(handles=phase_ax.lines[:1], loc="lower left", bbox_to_anchor=(0, 1.015),
                    borderaxespad=0, fontsize=9, frameon=False)
    amp_ax.set_ylabel("公共复谱幅值 |S|（归一化）")
    phase_ax.set_ylabel("展开相位（rad）")
    active = np.zeros(len(frame), dtype=bool)
    active[used] = True
    wave_ax.plot(frame, raw, ".", ms=3.5, color=_MUTED, label=f"观测 R{row} C{column}", zorder=3)
    wave_ax.plot(frame, np.where(active, predicted, np.nan), color=_COLORS[0], lw=1.25, label="拟合")
    if "envelope" in waveforms:
        envelope = waveforms["envelope"][reference]
        dc = waveforms["background"][reference]
        for sign in (1, -1):
            boundary = np.where(active, dc + sign * envelope, np.nan)
            wave_ax.plot(frame, boundary, "--", color=_COLORS[2], lw=.95,
                         label="包络" if sign == 1 else "_nolegend_")
    wave_ax.set_ylabel("灰度（计数）")
    _legend(wave_ax, 3)
    residual = np.full(len(raw), np.nan)
    residual[used] = raw[used] - predicted[used]
    res_ax.axhline(0, color=_MUTED, lw=.8)
    rms = np.sqrt(np.mean(residual[used]**2))
    res_ax.plot(frame, residual, ".-", ms=2.8, lw=.85, color=_COLORS[1],
                label=f"拟合帧残差 RMS {rms:.3g} 计数")
    _legend(res_ax)
    res_ax.set_ylabel("观测 − 拟合（计数）")
    for ax in (wave_ax, res_ax):
        ax.set_xlabel("原始帧号")
        ax.set_xlim(1, len(raw))
    _style((amp_ax, phase_ax, wave_ax, res_ax))


def plot_trajectories(figure, traces):
    """每种工况单独一行，保留原帧下标和真实缺口，纵轴使用机械位移。"""
    figure.clear()
    multiple = len(traces) > 1
    if multiple:
        # 多工况同列共用量程，避免同一种振动仅因自动缩放看起来更大。
        axes = figure.subplots(len(traces), 2, squeeze=False, sharex=True, sharey="col")
    else:
        axes = [figure.subplots(2, sharex=True)]
    handles = {}
    for trace, (pos_ax, step_ax) in zip(traces, axes, strict=True):
        frames = np.arange(1, trace.nominal_nm.size + 1)
        support = np.isfinite(trace.observed_nm)
        step_support = np.isfinite(trace.intervals_nm) & support[:-1] & support[1:]
        if trace.effective is not None:
            support &= trace.effective
            step_support &= trace.effective[:-1] & trace.effective[1:]
        has_truth = trace.truth_nm is not None
        reference = trace.truth_nm if has_truth else trace.nominal_nm
        deviation = trace.observed_nm - trace.nominal_nm
        model = trace.modeled_nm - trace.nominal_nm
        baseline = reference - trace.nominal_nm

        # 统一扣除名义斜坡使纳米级振动可读。只在共同有效区消去一个零点差，
        # 保留步长漂移和条纹段之间的相对误差，不按各段分别调平。
        if has_truth and support.any():
            baseline = baseline - baseline[support].mean()
            deviation = deviation - deviation[support].mean()
        recovered = np.where(support, deviation, np.nan)
        step_delta = np.where(step_support, trace.intervals_nm - np.diff(reference), np.nan)
        if has_truth:
            truth = baseline if trace.effective is None else np.where(trace.effective, baseline, np.nan)
            pos_ax.plot(frames, truth, "--", lw=1.25, color=_COLORS[1], label="仿真真值")
        else:
            pos_ax.axhline(0, color=_MUTED, lw=.85, ls="--", label="名义位置")
            if not support.all():
                pos_ax.plot(frames, np.where(~support, model, np.nan), ":", color=_MUTED, lw=1.1,
                            label="无支持帧的模型预测")
        pos_ax.plot(frames, recovered, ".-", ms=2.8, color=_COLORS[0], lw=1.1, label="恢复位置")
        for line in pos_ax.lines:
            handles[line.get_label()] = line

        step_ax.axhline(0, color=_MUTED, lw=.8)
        step_name = "相对仿真真值" if has_truth else "相对名义步长"
        step_ax.plot(frames[1:], step_delta, ".-", ms=3.1, lw=1.0, color=_COLORS[2], label=step_name)
        pos_ax.set_ylabel("相对名义位置（nm）")
        step_ax.set_ylabel("步长误差（nm）" if has_truth else "步长偏差（nm）")

        name = "\n".join(wrap(trace.label, width=30 if multiple else 56, break_on_hyphens=False))
        pos_ax.set_title(name, fontsize=10, loc="left", pad=7, parse_math=False)
        if has_truth and support.any():
            pos_rms = np.sqrt(np.mean((recovered[support] - baseline[support])**2))
            metrics = [f"位置 RMSE {pos_rms:.2f} nm"]
            if step_support.any():
                step_rms = np.sqrt(np.mean(step_delta[step_support]**2))
                metrics.append(f"步长 RMSE {step_rms:.2f} nm")
            subtitle = "  ·  ".join(metrics)
        else:
            subtitle = f"名义步长 {np.diff(trace.nominal_nm)[0]:.3g} nm"
        separator = "\n" if multiple and has_truth else "  ·  "
        step_ax.set_title(f"{subtitle}{separator}{support.sum()} 帧 / {step_support.sum()} 步",
                          loc="left", fontsize=9, pad=7)
        for ax in (pos_ax, step_ax):
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            ax.margins(x=.02, y=.12)
    if multiple:
        axes[-1, 0].set_xlabel("原始帧号")
    axes[-1][1].set_xlabel("原始帧号（步长标在后一帧）")
    figure.legend(handles=list(handles.values()), loc="outside lower center",
                  ncols=len(handles), frameon=False, fontsize=9)
    _style(axes)


def convergence_state(fit):
    state = _STOP_REASONS.get(fit["termination"], fit["termination"])
    return f"{state} · 已接受 {fit['acceptedSteps']} 次更新"


def plot_convergence(figure, result):
    fit = result.extras["bridgev2_fit"]
    n = len(fit["objective"])
    iteration = np.arange(n)
    objective_ax, criterion_ax = _axes(figure, 2, sharex=True)
    count = fit["referenceSamples"]
    objective_ax.plot(iteration, fit["dataLoss"] / count, "o-", ms=3.3, color=_COLORS[0],
                      lw=1.5, label="灰度加权残差平方均值")
    refreshed = np.flatnonzero(fit["regularizerReset"] & (iteration != 0))
    for j, (lo, hi) in enumerate(zip(np.r_[0, refreshed], np.r_[refreshed, n], strict=True)):
        selected = slice(lo, hi)
        objective_ax.plot(iteration[selected], fit["objective"][selected] / count, "s--", ms=2.9,
                          color=_COLORS[1], lw=1.25, label="含运动惩罚的总目标" if j == 0 else "_nolegend_")
    objective_ax.set_ylabel("每个灰度样本的目标值")
    thresholds = (("relativeDropHistory", fit["relativeDropLimit"], "目标相对下降"),
                  ("maxScaledUpdateHistory", fit["scaledUpdateLimit"], "最大归一化更新"),
                  ("scaledGradientHistory", fit["gradientLimitHistory"], "缩放梯度"))
    for i, (key, limit, name) in enumerate(thresholds):
        line = fit[key] / limit
        # 检验量属于从 j 到 j+1 的更新。把判据标在更新完成的迭代号。
        criterion_ax.plot(iteration[1:], line[:-1], marker=("o", "s", "^")[i],
                          color=_COLORS[i], lw=1.15, ms=3.2, label=name)
    criterion_ax.axhline(1, color=_MUTED, lw=.85, linestyle="--", label="收敛阈值")
    criterion_ax.set_yscale("symlog", linthresh=.1)
    criterion_ax.set_ylim(bottom=0)
    criterion_ax.set_ylabel("诊断量 / 对应阈值")
    criterion_ax.set_xlabel("已接受更新次数（0 为初始化）")
    criterion_ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
    for j, i in enumerate(refreshed):
        objective_ax.axvline(i, color=_MUTED, linestyle=":", lw=1,
                             label="运动惩罚更新" if j == 0 else "_nolegend_")
        criterion_ax.axvline(i, color=_MUTED, linestyle=":", lw=1)
    _legend(objective_ax, 3)
    _legend(criterion_ax, 4)
    figure.supxlabel(convergence_state(fit) + f"    三项判据须连续 {fit['consecutiveRequired']} 次满足",
                     fontsize=9, color=_MUTED)
    _style((objective_ax, criterion_ax))


def _panel_caption(label, unit):
    from app.plotting.origin_project import _AXES
    unit = "counts" if unit == "计数" else unit
    return f"{_AXES[label]} ({unit})" if unit else _AXES[label]


def _draw_panels(figure, kind, result):
    from app.plotting.origin_project import _legend_name

    panels = panel_profiles(result, kind)
    figure.clear()
    share = kind != ALIGNMENT
    heights = [1.8, 1] if kind == ENVELOPE else None
    axes = figure.subplots(len(panels), 1, sharex=share, height_ratios=heights)
    if kind == ALIGNMENT:
        axes[2].sharex(axes[1])
        axes[2].sharey(axes[1])
    _style(axes)
    colors = (*_COLORS, "#7956A4")
    for i, (ax, panel) in enumerate(zip(axes, panels, strict=True)):
        ax.set_ylabel(_panel_caption(panel.ylabel, panel.yunit), fontsize=10)
        if i == len(panels)-1 or (kind == ALIGNMENT and i == 0):
            ax.set_xlabel(_panel_caption(panel.xlabel, panel.xunit))
        if not panel.xunit:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        if panel.heatmap is not None:
            values = panel.heatmap["matrix"]
            nrows, ncols = values.shape
            ax.grid(False)
            img = ax.imshow(values, cmap="viridis_r", origin="lower", aspect="auto",
                            extent=(.5, ncols+.5, .5, nrows+.5), vmin=0, vmax=1,
                            interpolation="nearest")
            bar = figure.colorbar(img, ax=ax, pad=.025, aspect=18)
            bar.set_label("Normalized envelope")
            continue
        for j, curve in enumerate(panel.curves):
            model = curve.name == "公共波形"
            color = "#14232F" if model else colors[j % len(colors)]
            style = "--" if model or curve.name == "数量门限" else "-"
            ax.plot(curve.x, curve.y, color=color, ls=style, lw=2., label=_legend_name(curve.name),
                    marker="o" if kind == UPDATES or len(curve.x) == 1 else None, ms=3)
        if panel.log_y:
            ax.set_yscale("log")
        if panel.x_range:
            ax.set_xlim(*panel.x_range)
        if kind == ORDER:
            check = result.extras["bridgev2_fit"].get("orderCheck")
            if check and check["accepted"]:
                for f in check["fromFrames"]:
                    ax.axvspan(f, f + 1, color="#D59C22", alpha=.17, zorder=0)
        if kind == ALIGNMENT and i:
            ax.set_title(panel.name, loc="left", fontsize=10, pad=5)
            if i == 1:
                ax.tick_params(labelbottom=False)
        if kind != ALIGNMENT and len(panel.curves) > 1 and (i == 0 or kind == ENVELOPE):
            _legend(ax, len(panel.curves))
        ax.margins(x=.015, y=.1)
    if kind == ALIGNMENT:
        handles, labels = axes[1].get_legend_handles_labels()
        axes[0].legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.015),
                       fontsize=9, frameon=False, ncols=len(labels), borderaxespad=0)
    if kind == UPDATES and not np.isfinite(panels[0].curves[0].y).any():
        axes[0].text(.5, .5, "本轮没有已接受的更新", transform=axes[0].transAxes, ha="center")


def draw_bridge_figure(figure, kind, result, *, traces=None, reference=0):
    if kind == SPECTRUM:
        plot_spectrum_waveform(figure, result, reference)
    elif kind == TRAJECTORY:
        selected = traces if traces is not None else [Trajectory.from_result(result, "本轮扫描")]
        plot_trajectories(figure, selected)
    elif kind == CONVERGENCE:
        plot_convergence(figure, result)
    elif kind in PANEL_LABELS:
        _draw_panels(figure, kind, result)
    else:
        raise ValueError(f"未知重心版诊断图类型 {kind}。")
