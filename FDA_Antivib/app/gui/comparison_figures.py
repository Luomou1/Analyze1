"""共用高度色标的二维图及双曲线轮廓画布。"""
from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseEvent, MouseButton
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QSizePolicy

from app.core.height_comparison import ComparisonData, PixelPoint, ProfileComparison, ProfilePath, profile_coordinates
from app.gui.mpl_canvas import TabFigureCanvas
from app.gui.mpl_font import configure_matplotlib_fonts
from app.plotting.brightness import apply_height_lighting
from app.plotting.surface_style import SURFACE_CMAP

configure_matplotlib_fonts()


class ComparisonFigure(TabFigureCanvas):
    def __init__(self) -> None:
        super().__init__(Figure(figsize=(10, 6), dpi=100, constrained_layout=True))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def show_message(self, message: str) -> None:
        self.figure.clear()
        self.figure.text(0.5, 0.5, message, ha='center', va='center', color='#64748b', wrap=True)
        self.draw_idle()


class ComparisonMapCanvas(ComparisonFigure):
    path_selected = Signal(ProfilePath)
    point_selected = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.axes: tuple[Axes, ...] = ()
        self._common_shape = (0, 0)
        self._selecting = False
        self._first_point: PixelPoint | None = None
        self._overlays: list[Line2D] = []
        self._connection = self.mpl_connect('button_press_event', self._on_click)
        self.show_message('导入两组高度文件后显示二维对比。')

    def clear_data(self) -> None:
        self.axes = ()
        self._overlays.clear()
        self.set_selecting(False)
        self.show_message('请选择两组高度文件并点击“导入并对比”。')

    def draw_comparison(self, data: ComparisonData) -> None:
        self.figure.clear()
        self._overlays.clear()
        self._common_shape = data.common_shape
        first = self.figure.add_subplot(121)
        second = self.figure.add_subplot(122, sharex=first, sharey=first)
        self.axes = (first, second)
        for axes, values, letter, name in zip(self.axes, (data.first, data.second), ('A', 'B'), data.names, strict=True):
            image = axes.imshow(values, origin='upper', aspect='equal', interpolation='nearest',
                                cmap=SURFACE_CMAP, vmin=data.height_limits[0], vmax=data.height_limits[1])
            axes.set_title(f'{letter}：{name}', fontsize=10, wrap=True)
            axes.set_xlabel('X(pixels)')
            axes.set_ylabel('Y(pixels)')
            # 显示坐标与侧栏的 1 起点编号一致，底层数组及取样始终使用 0 起点。
            image.set_extent((0.5, values.shape[1] + 0.5, values.shape[0] + 0.5, 0.5))
            apply_height_lighting(self, image)
        rows = max(data.first.shape[0], data.second.shape[0])
        cols = max(data.first.shape[1], data.second.shape[1])
        first.set_xlim(0.5, cols + 0.5)
        first.set_ylim(rows + 0.5, 0.5)
        self.figure.colorbar(image, ax=list(self.axes), fraction=0.025, pad=0.025, label='高度（nm）')
        self.draw_idle()

    def set_selecting(self, active: bool) -> None:
        self._selecting = active
        self._first_point = None

    def draw_path(self, path: ProfilePath) -> None:
        self._remove_overlays()
        for axes in self.axes:
            self._overlays.extend(axes.plot([path.start[0] + 1, path.end[0] + 1],
                                           [path.start[1] + 1, path.end[1] + 1],
                                           color='#111827', marker='o', markerfacecolor='white', linewidth=1.5))
        self.draw_idle()

    def _remove_overlays(self) -> None:
        for line in self._overlays:
            line.remove()
        self._overlays.clear()

    def _on_click(self, event: MouseEvent) -> None:
        if not self._selecting or event.button != MouseButton.LEFT or event.inaxes not in self.axes:
            return
        if event.xdata is None or event.ydata is None:
            return
        if self.toolbar is not None and self.toolbar.mode:
            self.point_selected.emit('请先关闭工具栏的缩放或平移模式，再选择轮廓端点。')
            return
        point = (round(event.xdata) - 1, round(event.ydata) - 1)
        rows, cols = self._common_shape
        if not (0 <= point[0] < cols and 0 <= point[1] < rows):
            self.point_selected.emit('请选择两组数据的共同区域内的点。')
            return
        if self._first_point is None:
            self._first_point = point
            self.draw_path(ProfilePath(point, point))
            self.point_selected.emit(f'起点已选（{point[0] + 1}, {point[1] + 1}），请点击终点。')
            return
        if point == self._first_point:
            self.point_selected.emit('请选择两个不同的点。')
            return
        path = ProfilePath(self._first_point, point)
        self.set_selecting(False)
        self.path_selected.emit(path)

    def shutdown(self) -> None:
        self.set_selecting(False)
        self.mpl_disconnect(self._connection)


class ComparisonProfileCanvas(ComparisonFigure):
    def __init__(self) -> None:
        super().__init__()
        self.axes: Axes | None = None
        self.clear_data()

    def clear_data(self) -> None:
        self.axes = None
        self.show_message('导入数据后选择行、列或任意直线轮廓。')

    def draw_profile(self, profile: ProfileComparison, path: ProfilePath, names: tuple[str, str]) -> None:
        self.figure.clear()
        self.axes = self.figure.add_subplot(111)
        coordinates, axis = profile_coordinates(profile, path)
        roughness_labels: list[str] = []
        for values, label, color, letter in (
            (profile.first, names[0], '#0000ff', 'A'),
            (profile.second, names[1], '#ff0000', 'B'),
        ):
            self.axes.plot(coordinates, values, label=label, color=color, linestyle='-', linewidth=1.5)
            finite = values[np.isfinite(values)]
            if finite.size:
                # 每条轮廓以自身有效点均值为中线；只计算指标，不移动曲线。
                centered = finite - np.mean(finite)
                ra = float(np.mean(np.abs(centered)))
                rq = float(np.sqrt(np.mean(centered ** 2)))
                roughness_labels.append(f'{letter}: Ra={ra:.4f} nm, Rq={rq:.4f} nm')
            else:
                roughness_labels.append(f'{letter}: 无有效点')
        if path.start[1] == path.end[1]:
            title = f'第{path.start[1] + 1}行'
        elif path.start[0] == path.end[0]:
            title = f'第{path.start[0] + 1}列'
        else:
            title = '自选轮廓'
        self.axes.set_title(title + '\n' + '    '.join(roughness_labels), fontsize=11)
        self.axes.set_xlabel(f'{axis}(pixels)')
        self.axes.set_ylabel('高度（nm）')
        self.axes.grid(alpha=0.2)
        self.axes.legend(loc='best')
        self.draw_idle()
