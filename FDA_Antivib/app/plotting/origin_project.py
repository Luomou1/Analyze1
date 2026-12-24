"""在独立的 Origin 会话中建表作图，不附着到用户已打开的工程。"""
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.ticker import MaxNLocator
from app.plotting.bridge_panels import EXTRA_AXES, EXTRA_LEGEND

_LINE_TEMPLATE = "Y轴折线"
_CURVE_WIDTH_PT = 2.0

# 只翻译图上可见的坐标轴和图例，源表的长名称、单位、备注与工况名保持原文。
_AXES = {
    **EXTRA_AXES,
    "原始帧号": "Frame number", "原始帧号（后一帧）": "End frame number",
    "累计位置": "Scan position", "单程轴向角波数": "Axial wavenumber",
    "公共复谱幅值": "Normalized magnitude", "公共复频谱相位": "Spectral phase",
    "帧频率": "Frequency", "残差幅值": "Residual amplitude",
    "参考块百分位": "Reference percentile", "灰度残差均方根": "Residual RMS",
    "灰度": "Intensity", "灰度残差": "Residual", "相对名义位置": "Position deviation",
    "步长误差": "Step error", "步长偏差": "Step deviation", "已接受更新次数": "Accepted iterations",
    "每个灰度样本的目标值": "Cost per sample", "诊断量与阈值之比": "Criterion / threshold",
}
_LEGEND = {
    **EXTRA_LEGEND,
    "名义扫描路线": "Nominal", "估计扫描路线": "Estimated",
    "最终幅值": "Final", "初始幅值": "Initial", "离散谱点": "Samples", "K0": "K0",
    "公共复频谱相位": "Phase", "初始公共波形": "Initial", "最终公共波形": "Final",
    "名义位置": "Nominal", "首尾预测": "Extrapolated", "有效估计": "Recovered", "预测步长": "Predicted",
    "残差幅值": "Amplitude", "全部参考块": "All references", "固定名义步长": "Nominal step",
    "估计统一步长": "Fitted step", "逐帧估计位置": "Nonuniform scan",
    "观测灰度": "Measured", "拟合灰度": "Fitted", "包络上界": "Upper envelope", "包络下界": "Lower envelope",
    "观测灰度减拟合灰度": "Residual", "仿真真值": "Ground truth", "恢复位置": "Recovered",
    "相对仿真真值": "Step error", "相对名义步长": "Step deviation",
    "灰度加权残差平方均值": "Weighted MSE", "总目标": "Total cost", "目标相对下降": "Relative cost drop",
    "最大归一化更新": "Scaled step", "缩放梯度": "Scaled gradient", "收敛阈值": "Threshold",
}


def _legend_name(name):
    reference = re.fullmatch(r"参考块(\d+) R\d+ C\d+", name)
    if reference:
        return f"Ref. {reference[1]}"
    segment = re.fullmatch(r"总目标第(\d+)段", name)
    return f"Total cost {segment[1]}" if segment else _LEGEND[name]


def _tick_step(low, high, bins=7):
    ticks = MaxNLocator(nbins=bins, integer=True).tick_values(low, high)
    return float(ticks[1] - ticks[0])


def _heatmap(profile, sheet, op):
    """在原模板中挂接原生矩阵，另以工作表保留热力图每行的参考块来源。"""
    e = profile.heatmap
    rows, frames = e["matrix"].shape
    for j, (title, values, unit) in enumerate((
        ("参考块序号", np.arange(1, rows+1), ""), ("图像行", e["coordinates"][:, 0], "像素"),
        ("图像列", e["coordinates"][:, 1], "像素"), ("峰值帧", e["peakFrame"], ""),
        ("包络峰值", e["peakValue"], "计数"),
    )):
        sheet.from_list(j, values.tolist(), title, unit, profile.name, "Y" if j else "X")
    matrix = op.new_sheet("m", lname="归一化干涉包络")
    matrix.get_book().lname = "干涉包络矩阵"
    matrix.name = "归一化包络"
    matrix.from_np(np.ascontiguousarray(e["matrix"], dtype=float))
    matrix.xymap = (1, frames, 1, rows)
    matrix.activate()
    op.lt_exec(f"plotm plot:=105 ogl:=<new template:={_LINE_TEMPLATE}>;")
    graph = op.find_graph()
    if graph is None or len(graph) != 1 or len(graph[0].plot_list()) != 1:
        raise RuntimeError("Origin 无法绘制干涉包络矩阵。")
    layer = graph[0]
    layer.activate()
    layer.set_xlim(.5, frames+.5, _tick_step(0, frames, 9))
    layer.set_ylim(.5, rows+.5, _tick_step(0, rows))
    plot = layer.plot_list()[0]
    levels = plot.zlevels
    levels.update(minors=19, levels=[0., .2, .4, .6, .8, 1.])
    plot.zlevels = levels
    plot.colormap = "Viridis.pal"
    legend = layer.label("Legend")
    if legend:
        legend.show = False
    layer.label("XB").text = _AXES[profile.xlabel]
    layer.label("YL").text = _AXES[profile.ylabel]
    layer.lt_exec("page.ytitle=16;page.xtitle=12;")
    if not layer.label("Spectrum1"):
        layer.lt_exec("spectrum;")
    # 先让 Origin 完成颜色标尺的初始化，再按矩阵的轴坐标放在图框右侧。
    op.lt_exec("doc -uw; sec -p 0.3;")
    op.lt_exec(f"spectrum1.x={.5+1.14*frames}; spectrum1.y={.5+rows/2};")
    return graph


def _plot(profile, sheet, op):
    """与在 Origin 中选中工作表后从用户模板绘图相同，保留模板的曲线分组。"""
    if profile.heatmap is not None:
        return _heatmap(profile, sheet, op)
    col = 0
    previous_x = None
    for curve in profile.curves:
        # 同横轴用 XYY，K0 参考线与谱的横轴不同，使用 XYXY。
        if previous_x is None or not np.array_equal(previous_x, curve.x, equal_nan=True):
            sheet.from_list(col, curve.x.tolist(), profile.xlabel, profile.xunit, profile.name, "X")
            previous_x = curve.x
            col += 1
        sheet.from_list(col, curve.y.tolist(), curve.name, profile.yunit, profile.name, "Y")
        col += 1
    if not col:
        raise ValueError(f"{profile.name} 没有可绘制的曲线。")

    # 原生“选列后绘图”加载整组样式。逐条 add_plot 会丢失模板的颜色递增规则。
    # 命令中只使用程序内的模板名和列数，不拼入样品名或输入路径。
    sheet.activate()
    # 离散点单独挂接到同一图层，保留真实的波数坐标，不让它们再连成一条折线。
    scatter = profile.curves[-1].name == "离散谱点"
    last = col-2 if scatter else col
    op.lt_exec(f"worksheet -s 1 0 {last} 0; worksheet -p 200 {_LINE_TEMPLATE};")
    graph = op.find_graph()
    if scatter and graph is not None and len(graph) == 1:
        points = graph[0].add_plot(sheet, coly=col-1, colx=col-2, type="s")
        points.symbol_size = 5
    if graph is None or len(graph) != 1 or len(graph[0].plot_list()) != len(profile.curves):
        raise RuntimeError(f"Origin 未能用 {_LINE_TEMPLATE} 模板正确绘制{profile.name}。")
    layer = graph[0]
    layer.activate()
    if profile.x_range:
        layer.set_xlim(*profile.x_range, _tick_step(*profile.x_range))
    if scatter:
        top = profile.curves[2].y[-1]
        layer.set_ylim(0., 1.08*top, MaxNLocator(nbins=6).tick_values(0., top)[1])
    if profile.xlabel == "参考块百分位":
        layer.set_xlim(0, 100, 20)
    if profile.log_y:
        # Origin 切换到对数轴时会重置副刻度，保留用户模板中的设置。
        minor_ticks = layer.get_int("y.minorticks")
        values = np.concatenate([curve.y for curve in profile.curves])
        lower, upper = np.floor(np.log10(values.min())), np.ceil(np.log10(values.max()))
        upper = max(lower + 1, upper)
        layer.axis("y").scale = "log10"
        layer.set_ylim(10.**lower, 10.**upper, max(1., np.ceil((upper-lower)/7)))
        layer.set_int("y.minorticks", minor_ticks)
    # 图中实测灰度用散点，避免与拟合线互相遮挡。只解除该图的曲线联动。
    if profile.curves[0].name == "观测灰度":
        layer.group(False)
        # 解除分组会重建图层的绘图对象，必须重新取句柄后再设散点样式。
        layer.plot_list()[0].set_cmd("-k 1", "-l 0")
        layer.plot_list()[0].symbol_size = 4.0
    plots = layer.plot_list()
    colors = {"最终幅值": "#ba301f", "初始幅值": "#205fb2", "离散谱点": "#ba301f",
              "初始公共波形": "#205fb2", "最终公共波形": "#ba301f", "K0": "#747474"}
    for index in range(1, len(profile.curves) + 1):
        name = profile.curves[index-1].name
        if name in ("K0", "初始幅值", "初始公共波形", "收敛阈值", "首尾预测", "预测步长", "包络上界", "包络下界"):
            plots[index-1].set_cmd("-d 1")
        if name == "最终公共波形":
            plots[index-1].set_cmd("-d 0")
        if name in colors:
            plots[index-1].color = colors[name]
        layer.set_float(f"plot{index}.line.width", _CURVE_WIDTH_PT)
    # 只替换文字。沿用模板的标题对象、字体、轴线和刻度；避免四位数刻度与标题相交。
    for tag, text, unit in (("XB", profile.xlabel, profile.xunit), ("YL", profile.ylabel, profile.yunit)):
        axis_unit = {"计数": "counts", "周/帧": "cycles/frame"}.get(unit, unit)
        layer.label(tag).text = f"{_AXES[text]} ({axis_unit})" if axis_unit else _AXES[text]
    layer.lt_exec("page.ytitle=16; page.xtitle=12;")
    legend = layer.label("Legend")
    if legend:
        # 线段样例随 Origin 曲线联动。文字不引用中文列名，以免重开后恢复成中文。
        legend.text = "\n".join(fr"\l({i}) {_legend_name(c.name)}" for i, c in enumerate(profile.curves, 1))
        if len(profile.curves) == 1:
            legend.show = False
        else:
            # 优先放右上。比较两处图例所占范围内的数据点，避免遮住曲线末端。
            if profile.log_y:
                top = 10.**(upper - .10 * (upper-lower))
                layer.lt_exec(f"legend.x=layer.x.to-0.03*(layer.x.to-layer.x.from)-legend.dx/2; legend.y={top:.15g};")
                return graph
            x0, x1, _ = layer.xlim
            y0, y1, _ = layer.ylim
            width = op.lt_float("legend.dx") + .04 * (x1 - x0)
            height = op.lt_float("legend.dy") + .04 * (y1 - y0)
            def covered(left):
                return sum(np.count_nonzero((c.y >= y1 - height) &
                           ((c.x <= x0 + width) if left else (c.x >= x1 - width))) for c in profile.curves)

            left_count, right_count = covered(True), covered(False)
            left = left_count < right_count
            if min(left_count, right_count) > 0 or profile.name in ("公共干涉波形", "全帧相邻步长"):
                # 两侧都有数据时给图例留出空间，避免遮住波包顶点或步长峰值。
                space = .55 if profile.name == "公共干涉波形" else .25
                layer.set_ylim(y0, y1+space*(y1-y0), layer.ylim[2])
            anchor = ("layer.x.from+0.03*(layer.x.to-layer.x.from)+legend.dx/2" if left else
                      "layer.x.to-0.03*(layer.x.to-layer.x.from)-legend.dx/2")
            layer.lt_exec(f"legend.x={anchor}; legend.y=layer.y.to-0.03*(layer.y.to-layer.y.from)-legend.dy/2;")
    return graph


def _write(path, profiles, progress):
    try:
        import originpro as op
    except ImportError as exc:
        raise RuntimeError(f"无法加载 Origin 自动化组件。{exc}") from exc
    try:
        # originpro 默认创建独立实例。不要调用 attach，以免影响用户当前的文档。
        op.set_show(False)
        template = Path(op.path("u")) / f"{_LINE_TEMPLATE}.otpu"
        if not template.is_file():
            raise FileNotFoundError(f"未找到 Origin 用户模板 {template}")
        book = op.find_book() or op.new_book()
        book.lname = "扫描路线与重建诊断" if len(profiles) > 1 else "扫描路线"
        graphs = []
        for index, profile in enumerate(profiles):
            sheet = book[0] if index == 0 else book.add_sheet()
            title = re.sub(r'[^\w .（）-]', " ", profile.name).strip()
            sheet.name = f"{index+1:02d} {title[:26]}"
            graph = _plot(profile, sheet, op)
            graph.lname = f"{index+1:02d} {profile.name}"
            graphs.append(graph)
            if progress:
                progress(index + 1)
        graphs[0].activate()
        if not op.save(str(path)) or not path.is_file() or not path.stat().st_size:
            raise OSError("Origin 未能保存工程，请检查输出目录和文件占用。")
    finally:
        op.exit()


def save_origin_project(path, profiles, progress=None):
    """完整写出后再替换目标文件。模板或 Origin 不可用时不改动旧工程。"""
    target = Path(path).absolute()
    if target.suffix.lower() != ".opju" or not profiles:
        raise ValueError("请选择 .opju 工程文件并确认当前存在可绘制的数据。")
    with TemporaryDirectory(dir=target.parent, prefix=".origin-") as folder:
        staged = Path(folder) / target.name
        _write(staged, profiles, progress)
        staged.replace(target)
