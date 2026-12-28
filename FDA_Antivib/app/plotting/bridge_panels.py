"""主程序和 Origin 共用的重心版诊断数据，所有量均来自同一次重建。"""
from dataclasses import dataclass

import numpy as np


ENVELOPE = "bridgev2_envelope"
ALIGNMENT = "bridgev2_alignment"
UNCERTAINTY = "bridgev2_uncertainty"
ORDER = "bridgev2_order"
UPDATES = "bridgev2_updates"
PANEL_LABELS = {
    ENVELOPE: "干涉包络与有效参考块数量",
    ALIGNMENT: "多参考块公共波形对齐",
    UNCERTAINTY: "扫描位置与相邻步长估计标准差",
    ORDER: "条纹级次修正前后对比",
    UPDATES: "复频谱、扫描位置与参考高度收敛过程",
}
EXTRA_AXES = {
    "参考块序号": "Reference index", "有效参考块数": "Valid reference count",
    "相对位移": "Relative displacement", "归一化灰度": "Normalized intensity",
    "位置标准差": "Position standard deviation", "步长标准差": "Step standard deviation",
    "相邻步长": "Step size", "复频谱相对变化量": "Relative spectrum change",
    "扫描位置更新均方根": "RMS position update", "参考高度更新均方根": "RMS height update",
}
EXTRA_LEGEND = {
    "有效参考块": "Valid count", "数量门限": "Threshold", "公共波形": "Common waveform",
    "位置标准差": "Position SD", "步长标准差": "Step SD",
    "修正前": "Before correction", "修正后": "After correction", "保留原解": "Original fit",
    "首次拟合": "First fit", "级次复核拟合": "Refit", "未采用的复核拟合": "Rejected refit",
    "无已接受更新": "No accepted updates", "初始化": "Initial",
}


def panel_status(result, kind):
    data = result.extras
    if kind == ENVELOPE:
        e = data["bridgev2_envelope"]
        return f"{len(e['matrix'])} 个参考块按包络峰帧排序，每行按自身峰值归一化。计数使用原始灰度门限。"
    if kind == ALIGNMENT:
        src = data["bridgev2_alignment"]["coordinates"]
        return "共用最终拟合参数，仅改变横坐标 · " + "  ·  ".join(
            f"参考块 {i}（行 {r}，列 {c}）" for i, (r, c) in enumerate(src, 1))
    if kind == UNCERTAINTY:
        return "位置标准差以各连续条纹段的信息最强帧为基准。数值表示当前解附近的不确定度，缺测处断开。"
    check = data["bridgev2_fit"].get("orderCheck")
    if kind == ORDER:
        prediction = data["bridgev2_fit"].get("gapPrediction")
        if prediction:
            return f"暗区及交界由 {prediction['model']} 预测，首尾保留初始化间隔。虚线为预测步长。"
        if "freeIntervals" in data["bridgev2_fit"]:
            return "仅更新连续有效区域内可辨识的间隔。虚线保留初始化步长。"
        if not check:
            return "本轮未触发条纹级次复核，仅显示原解。"
        if not check["accepted"]:
            return "复核拟合未满足采用条件，本轮保留原解。"
        pairs = "、".join(f"{i}–{i+1}" for i in check["fromFrames"])
        return f"第 {pairs} 帧触发级次复核。两次拟合采用相同的运动权重。"
    if not data["bridgev2_fit"]["acceptedSteps"]:
        return "本轮没有已接受的更新，未生成更新量。"
    return ("首次拟合和复核拟合分别从第 1 次已接受更新开始计数。" if check
            else "只记录已接受的更新。位置与高度按均方根计算，复频谱按相对二范数计算。")


@dataclass(frozen=True)
class Curve:
    name: str
    x: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Profile:
    name: str
    xlabel: str
    ylabel: str
    curves: tuple[Curve, ...]
    xunit: str = ""
    yunit: str = ""
    heatmap: dict | None = None
    log_y: bool = False
    x_range: tuple[float, float] | None = None


def _alignment_profiles(data, frames):
    a = data["bridgev2_alignment"]
    names = [f"参考块{i} R{r} C{c}" for i, (r, c) in enumerate(a["coordinates"], 1)]
    raw = tuple(Curve(name, frames, signal) for name, signal in zip(names, a["raw"], strict=True))
    yield Profile("多参考块原始信号", "原始帧号", "灰度", raw, yunit="计数")
    # 默认放大三条观测曲线在两种横坐标下共同覆盖的区域，工作表仍保留全部样本。
    axes = np.vstack((a["nominalNm"], a["estimatedNm"]))
    limits = None
    if np.isfinite(axes).any(axis=1).all():
        lo, hi = np.nanmin(axes, axis=1).max(), np.nanmax(axes, axis=1).min()
        if lo < 0 < hi:
            limits = (float(lo), float(hi))
    for key, title in (("nominalNm", "名义位置对齐（固定拟合参数）"), ("estimatedNm", "估计位置对齐（固定拟合参数）")):
        # 只改变横坐标。两幅图共用同一组参考高度、背景、增益和复谱合成波形。
        curves = tuple(Curve(name, axis, np.where(np.isfinite(axis), signal, np.nan))
                       for name, axis, signal in zip(names, a[key], a["normalized"], strict=True))
        model = Curve("公共波形", a["gridNm"], a["common"])
        yield Profile(title, "相对位移", "归一化灰度", (*curves, model), xunit="nm", x_range=limits)


def predicted_steps(frames, measured, model):
    """仅为画图取缺失步长。每段虚线与两侧实线共用端点，不跨越有效区。"""
    missing = ~np.isfinite(measured) & np.isfinite(model)
    if not missing.any():
        return ()
    starts, stops = np.flatnonzero(np.diff(np.r_[False, missing, False])).reshape(-1, 2).T
    values = np.where(missing, model, measured)
    parts = [slice(max(0, a-1), min(len(values), b+1)) for a, b in zip(starts, stops)]
    x = np.concatenate([np.r_[frames[s], np.nan] for s in parts])[:-1]
    y = np.concatenate([np.r_[values[s], np.nan] for s in parts])[:-1]
    return (Curve("预测步长", x, y),)


def _order_profiles(data, frames):
    fit = data["bridgev2_fit"]
    check = fit.get("orderCheck")
    delta = 1000 * data["scan_position_correction_um"]
    steps = 1000 * data["scan_step_used_um"]
    if "freeIntervals" in fit:
        initial = data["bridgev2_initial_positions_um"]
        offset = (initial - data["scan_positions_raw_um"])*1000
        pos = (Curve("初始化", frames, np.where(np.isfinite(delta), offset, np.nan)),
               Curve("有效估计", frames, delta))
        inc = (Curve("初始化", frames[1:], 1000*np.diff(initial)),
               Curve("有效估计", frames[1:], steps))
        prefix = "初始化与联合优化"
    elif check and check["accepted"]:
        # 两次拟合都在算法内部的扫描起点下表示。不能把解包初值当作修正前轨迹。
        before = np.full(len(frames), np.nan)
        before[fit["activeFrames"]] = check["firstPositionNm"]
        offset = before - (frames - 1) * data["nominal_step_um"] * 1000
        pos = (Curve("修正前", frames, np.where(np.isfinite(delta), offset, np.nan)),
               Curve("修正后", frames, delta))
        inc = (Curve("修正前", frames[1:], np.where(np.isfinite(steps), np.diff(before), np.nan)),
               Curve("修正后", frames[1:], steps))
        prefix = "级次修正前后"
    else:
        pos = (Curve("保留原解", frames, delta),)
        inc = (Curve("保留原解", frames[1:], steps),)
        prefix = "级次复核保留原解" if check else "未触发级次修正"
    yield Profile(prefix+"位置偏差", "原始帧号", "相对名义位置", pos, yunit="nm")
    inc += predicted_steps(frames[1:], steps, np.diff(data["bridgev2_model_positions_um"])*1000)
    yield Profile(prefix+"相邻步长", "原始帧号（后一帧）", "相邻步长", inc, yunit="nm")


def _update_profiles(fit):
    check = fit.get("orderCheck")
    if check:
        stage = "级次复核拟合" if check["accepted"] else "未采用的复核拟合"
        runs = [("首次拟合", check["firstUpdates"]), (stage, check["retryUpdates"])]
    else:
        runs = [("首次拟合", fit["parameterUpdates"])]
    for column, (title, unit) in enumerate((("复频谱相对变化量", ""),
                                            ("扫描位置更新均方根", "nm"),
                                            ("参考高度更新均方根", "nm"))):
        # 复核从新的初值开始，各自的第一个已接受更新均编号为 1。
        curves = tuple(Curve(name, np.arange(1, len(values)+1), values[:, column])
                       for name, values in runs if len(values))
        if not curves:
            # 没有接受过更新时只保留空数据，不能把收敛量写成零。
            curves = (Curve("无已接受更新", np.array([np.nan]), np.array([np.nan])),)
        positive = all(np.all(curve.y > 0) for curve in curves)
        yield Profile(title, "已接受更新次数", title, curves, yunit=unit, log_y=positive)


def panel_profiles(result, kind):
    data = result.extras
    frames = np.arange(1, len(data["scan_positions_used_um"])+1)
    if kind == ENVELOPE:
        e = data["bridgev2_envelope"]
        return (Profile("干涉包络热力图", "原始帧号", "参考块序号", (), heatmap=e),
                Profile("逐帧有效参考块数量", "原始帧号", "有效参考块数",
                        (Curve("有效参考块", frames, e["count"]),
                         Curve("数量门限", frames, np.full(len(frames), e["threshold"])))))
    if kind == ALIGNMENT:
        return tuple(_alignment_profiles(data, frames))
    if kind == UNCERTAINTY:
        return (Profile("扫描位置估计标准差", "原始帧号", "位置标准差",
                        (Curve("位置标准差", frames, data["bridgev2_position_std_nm"]),), yunit="nm"),
                Profile("相邻步长估计标准差", "原始帧号（后一帧）", "步长标准差",
                        (Curve("步长标准差", frames[1:], data["bridgev2_step_std_nm"]),), yunit="nm"))
    if kind == ORDER:
        return tuple(_order_profiles(data, frames))
    if kind == UPDATES:
        return tuple(_update_profiles(data["bridgev2_fit"]))
    raise ValueError(f"未知诊断图 {kind}")
