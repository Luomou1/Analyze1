"""BridgeV2 重心版的谱、轨迹与联合优化诊断图。"""

from dataclasses import dataclass, replace
from textwrap import wrap

import numpy as np
from matplotlib.ticker import MaxNLocator

from app.plotting.bridge_panels import (
    ALIGNMENT, ENVELOPE, ORDER, PANEL_LABELS, UPDATES, panel_profiles, predicted_steps,
)

from app.plotting.bridge_profiles import (
    ADDITIONAL, WAVEFORM, EXTENSION, VALIDATION, convergence_profiles, extension_profiles,
    fit_runs, spectrum_profiles, validation_profiles, waveform_profiles,
)

SPECTRUM = "bridgev2_spectrum_waveform"
TRAJECTORY = "bridgev2_trajectory"
CONVERGENCE = "bridgev2_convergence"
FIGURE_LABELS = {
    SPECTRUM: "公共复频谱与干涉波形估计",
    TRAJECTORY: "不同振动条件下的扫描轨迹恢复",
    CONVERGENCE: "联合优化收敛过程",
    **PANEL_LABELS,
    **ADDITIONAL,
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


def _plot_profile(ax, panel, *, legend=True):
    from .origin_project import _legend_name

    colors = (*_COLORS, "#785695")
    for i, c in enumerate(panel.curves):
        color = "#616970" if c.name in ("K0", "收敛阈值", "观测灰度") else colors[i % 4]
        style = "--" if c.name in ("初始幅值", "初始公共波形", "包络上界", "包络下界",
                                   "K0", "首尾预测", "预测步长", "收敛阈值") or c.name.startswith("总目标") else "-"
        points = c.name in ("离散谱点", "观测灰度")
        marker = "o" if points or panel.xlabel == "已接受更新次数" else None
        if c.name == "离散谱点":
            color = colors[0]
        ax.plot(c.x, c.y, label=_legend_name(c.name), color=color, linewidth=2.,
                ls="none" if points else style, marker=marker, ms=3.5, zorder=4 if points else 2)
    if panel.log_y:
        ax.set_yscale("log")
    if panel.xlabel.startswith(("原始帧号", "已接受更新次数")):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    ax.set_xlabel(_panel_caption(panel.xlabel, panel.xunit), fontsize=9)
    ax.set_ylabel(_panel_caption(panel.ylabel, panel.yunit), fontsize=9)
    ax.margins(x=.015, y=.08)
    if panel.name == "公共复谱幅值":
        ax.set_ylim(bottom=0)
    if panel.x_range:
        ax.set_xlim(*panel.x_range)
    if legend and len(panel.curves) > 1:
        _legend(ax, min(2, len(panel.curves)) if len(panel.curves) > 3 else len(panel.curves))


def plot_spectrum_waveform(figure, result, reference=0):
    axes = _axes(figure, 2, 2)
    for ax, panel in zip(axes.flat, spectrum_profiles(result, reference), strict=True):
        _plot_profile(ax, panel)
    axes[1, 1].axhline(0, color=_MUTED, lw=.8, ls="--")
    _style(axes)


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
        pos_ax.plot(frames, recovered, ".-", ms=2.8, color=_COLORS[0], lw=1.1, label="恢复位置")
        for line in pos_ax.lines:
            handles[line.get_label()] = line

        step_ax.axhline(0, color=_MUTED, lw=.8)
        step_name = "相对仿真真值" if has_truth else "相对名义步长"
        step_ax.plot(frames[1:], step_delta, ".-", ms=3.1, lw=1.0, color=_COLORS[2], label=step_name)
        if not has_truth:
            model_delta = np.diff(trace.modeled_nm) - np.diff(trace.nominal_nm)
            for c in predicted_steps(frames[1:], step_delta, model_delta):
                step_ax.plot(c.x, c.y, "--", color=_COLORS[1], label=c.name)
        for line in step_ax.lines:
            if not line.get_label().startswith("_"):
                handles[line.get_label()] = line
        pos_ax.set_ylabel("Position deviation (nm)")
        step_ax.set_ylabel("Step error (nm)" if has_truth else "Step deviation (nm)")
        for ax in (pos_ax, step_ax):
            for line in ax.lines:
                if not line.get_label().startswith("_"):
                    line.set_linewidth(2.)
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
        axes[-1, 0].set_xlabel("Frame number")
    axes[-1][1].set_xlabel("End frame number")
    from .origin_project import _legend_name
    figure.legend(handles=list(handles.values()), labels=[_legend_name(name) for name in handles],
                  loc="outside lower center", ncols=min(4, len(handles)), frameon=False, fontsize=9)
    _style(axes)


def convergence_state(fit):
    state = _STOP_REASONS.get(fit["termination"], fit["termination"])
    return f"{state} · 已接受 {fit['acceptedSteps']} 次更新"


def plot_convergence(figure, result):
    runs = fit_runs(result)
    figure.clear()
    axes = figure.subplots(len(runs), 2, squeeze=False)
    _style(axes)
    for row, (title, fit) in enumerate(runs):
        panels = list(convergence_profiles(title, fit))
        for ax, panel in zip(axes[row], panels):
            _plot_profile(ax, panel)
            for i in np.flatnonzero(fit["regularizerReset"])[1:]:
                ax.axvline(i, color=_MUTED, ls=":", lw=1)
        if len(panels) < 2:
            axes[row, 1].set_axis_off()
            axes[row, 1].text(.5, .5, "本轮无已接受更新", transform=axes[row, 1].transAxes, ha="center")
        axes[row, 0].set_title(f"{title} · {convergence_state(fit)}", loc="left", fontsize=10, pad=38)
    figure.supxlabel("判据与阈值之比降至 1 以下，按连续两次判定收敛", fontsize=9)


def _draw_extra(figure, kind, result, reference):
    if kind == WAVEFORM:
        panels = list(waveform_profiles(result, reference))
    elif kind == EXTENSION:
        panels = list(extension_profiles(result))
    else:
        panels = list(validation_profiles(result))
    figure.clear()
    if not panels:
        figure.text(.5, .5, "没有可延拓的有效位置", ha="center")
        return
    axes = figure.subplots(len(panels), 1, squeeze=False)[:, 0]
    _style(axes)
    for ax, panel in zip(axes, panels):
        _plot_profile(ax, panel)
        if kind == VALIDATION:
            ax.set_title(panel.name, loc="left", fontsize=10, pad=28 if len(panel.curves)>1 else 6)


def _panel_caption(label, unit):
    from app.plotting.origin_project import _AXES
    unit = {"计数": "counts", "周/帧": "cycles/frame"}.get(unit, unit)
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
            style = "--" if model or curve.name in ("数量门限", "预测步长") else "-"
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
        if kind != ALIGNMENT and len(panel.curves) > 1 and (i == 0 or kind in (ENVELOPE, ORDER)):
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
    elif kind in ADDITIONAL:
        _draw_extra(figure, kind, result, reference)
    elif kind in PANEL_LABELS:
        _draw_panels(figure, kind, result)
    else:
        raise ValueError(f"未知重心版诊断图类型 {kind}。")
