from __future__ import annotations

"""平面分析和台阶分析一级页面。"""

from pathlib import Path
from typing import Literal, assert_never

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector
from pyvistaqt import QtInteractor
from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedLayout,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.surface_analysis import (
    PlaneAnalysisResult,
    StepAnalysisResult,
    StepMeasurement,
    analyze_plane,
    analyze_step,
    compute_step_height,
    load_height_matrix,
)
from app.gui.mpl_canvas import TabFigureCanvas
from app.gui.mpl_font import configure_matplotlib_fonts
from app.gui.widgets import SectionHeader
from app.gui.surface_controls import SurfaceControls
from app.core.surface_options import SurfaceOptions
from app.core.surface_processing import surface_stats
from app.core.surface_step_report import StepRegionReport, evaluate_regions, measurement_notes
from app.core.surface_three_regions import ThreeRegionMeasurement, ThreeRegionReport, evaluate_three_regions
from app.gui.surface_three_region_metrics import three_region_metric_lines
from app.gui.plane_region_panel import PlaneRegionPanel
from app.plotting.preview import build_normalized_surface_grid
from app.plotting.brightness import apply_height_lighting
from app.plotting.surface_jobs import SurfaceJobs, prepare_surface
from app.plotting.surface_style import SURFACE_CMAP, SurfaceDisplayControls, configure_surface_scene, surface_geometry, surface_color_limits, compact_scalar_bar

FONT_PROP = configure_matplotlib_fonts()


def _downsample_surface(data: np.ndarray, max_points: int = 160) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = data.shape
    row_step = max(1, int(np.ceil(rows / max_points)))
    col_step = max(1, int(np.ceil(cols / max_points)))
    reduced = data[::row_step, ::col_step]
    y = np.arange(0, rows, row_step, dtype=np.float64)[: reduced.shape[0]]
    x = np.arange(0, cols, col_step, dtype=np.float64)[: reduced.shape[1]]
    return reduced, x, y


def _profile_data(
    data: np.ndarray,
    orientation: str,
    index: int,
) -> tuple[np.ndarray, str, str]:
    rows, cols = data.shape
    if orientation == "column":
        resolved = max(0, min(int(index), cols - 1))
        return data[:, resolved], "行位置（像素）", f"第 {resolved + 1} 列轮廓"
    resolved = max(0, min(int(index), rows - 1))
    return data[resolved, :], "列位置（像素）", f"第 {resolved + 1} 行轮廓"


def _height_limits(data: np.ndarray) -> tuple[float, float]:
    """围绕主体高度对称留白，保留全分辨率极值，不改变测量数据。"""
    values = data[np.isfinite(data)]
    center = float(np.median(values))
    radius = max(center - float(values.min()), float(values.max()) - center)
    # 上下各留 10% 余量；完全平坦时使用 1 nm 的可见跨度。
    half_span = max(radius * 1.1, 0.5)
    return center - half_span, center + half_span


class ResultFigureCanvas(TabFigureCanvas):
    """单个标签页只绘制一张结果图，避免多子图拥挤和重复渲染。"""

    def __init__(self) -> None:
        self.figure = Figure(figsize=(10, 7), dpi=100, constrained_layout=True)
        super().__init__(self.figure)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._profile_values: np.ndarray | None = None
        self._profile_axes = None
        self._profile_points: list[int] = []
        self._profile_artists: list[object] = []
        self._profile_click_connection = self.mpl_connect("button_press_event", self._on_profile_click)
        self.show_message("请选择高度文件并开始分析。")

    def show_message(self, message: str) -> None:
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        axes.axis("off")
        axes.text(0.5, 0.5, message, ha="center", va="center", color="#64748b", fontsize=12)
        self.draw_idle()

    @staticmethod
    def _draw_surface(
        axes,
        data: np.ndarray,
        title: str,
        z_limits: tuple[float, float] | None = None,
    ) -> None:
        reduced, x, y = _downsample_surface(data)
        xx, yy = np.meshgrid(x, y)
        axes.plot_surface(
            xx,
            yy,
            reduced,
            cmap="viridis",
            linewidth=0,
            edgecolor="none",
            antialiased=True,
            shade=True,
        )
        axes.set_title(title)
        axes.set_xlabel("X（像素）")
        axes.set_ylabel("Y（像素）")
        axes.set_zlabel("高度（nm）")
        if z_limits is not None and z_limits[0] < z_limits[1]:
            axes.set_zlim(z_limits)
        axes.invert_yaxis()
        axes.view_init(elev=32, azim=-105)

    def draw_surface(
        self,
        data: np.ndarray,
        title: str,
        z_limits: tuple[float, float] | None = None,
    ) -> None:
        self.figure.clear()
        axes = self.figure.add_subplot(111, projection="3d")
        self._draw_surface(axes, data, title, z_limits)
        self.draw_idle()

    def draw_height_map(self, data: np.ndarray, title: str) -> None:
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        image = axes.imshow(data, cmap=SURFACE_CMAP, origin="upper", aspect="equal", interpolation="nearest",
                            vmin=surface_color_limits(data)[0], vmax=surface_color_limits(data)[1])
        axes.set_title(title)
        axes.set_xlabel("X（像素）")
        axes.set_ylabel("Y（像素）")
        self.figure.colorbar(image, ax=axes, fraction=0.035, pad=0.025, label="高度（nm）")
        apply_height_lighting(self, image)
        self.draw_idle()

    def draw_layer_map(self, result: StepAnalysisResult) -> None:
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        layer_image = axes.imshow(
            result.cluster_map,
            cmap="coolwarm",
            origin="upper",
            aspect="equal",
            vmin=1,
            vmax=2,
        )
        axes.set_title("台阶高低层分割")
        axes.set_xlabel("X（像素）")
        axes.set_ylabel("Y（像素）")
        axes.contour(result.cluster_map, levels=[1.5], colors="black", linewidths=1.0, origin="upper")
        colorbar = self.figure.colorbar(layer_image, ax=axes, fraction=0.035, pad=0.025)
        colorbar.set_ticks([1.25, 1.75], labels=["低层", "高层"])
        self.draw_idle()

    def draw_layer_std(self, result: StepAnalysisResult) -> None:
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        values = [
            result.layer_stats["low"]["std"],
            result.layer_stats["high"]["std"],
        ]
        bars = axes.bar(["下表面", "上表面"], values, color=["#2563eb", "#ea580c"], width=0.58)
        axes.set_title("分层表面标准差")
        axes.set_ylabel("标准差（nm）")
        axes.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, values, strict=True):
            axes.text(
                bar.get_x() + bar.get_width() / 2.0,
                value,
                f"{value:.3f}",
                ha="center",
                va="bottom",
            )
        self.draw_idle()

    def draw_profile(
        self,
        data: np.ndarray,
        orientation: str,
        index: int,
        *,
        step_height: float | None = None,
    ) -> None:
        profile, x_label, title = _profile_data(data, orientation, index)
        self._profile_values = profile
        self._profile_points.clear()
        self._profile_artists.clear()
        if not np.any(np.isfinite(profile)):
            self.show_message("此轮廓没有有效高度点。")
            return
        mean = float(np.nanmean(profile))
        pv = float(np.nanmax(profile) - np.nanmin(profile))
        std = float(np.nanstd(profile))
        rms = float(np.sqrt(np.nanmean(profile ** 2)))
        maximum_index = int(np.nanargmax(profile))
        minimum_index = int(np.nanargmin(profile))

        self.figure.clear()
        axes = self.figure.add_subplot(111)
        self._profile_axes = axes
        axes.plot(profile, color="#b91c1c", linewidth=1.2)
        axes.scatter([maximum_index], [profile[maximum_index]], color="#15803d", label="最高点", zorder=3)
        axes.scatter([minimum_index], [profile[minimum_index]], color="#7e22ce", label="最低点", zorder=3)
        suffix = "" if step_height is None else f"，区域台阶高度差={abs(step_height):.3f} nm"
        axes.set_title(f"{title}（PV={pv:.3f} nm，Std={std:.3f} nm，RMS={rms:.3f} nm{suffix}）")
        axes.set_xlabel(x_label)
        axes.set_ylabel("高度（nm）")
        axes.grid(alpha=0.25)
        axes.legend(loc="best")
        axes.set_xlim(0, max(1, profile.size - 1))
        axes.text(
            0.01,
            0.02,
            "提示：在曲线上点击任意两点，可显示两点高度差",
            transform=axes.transAxes,
            color="#475569",
            fontsize=9,
            ha="left",
            va="bottom",
        )
        self.draw_idle()

    def _on_profile_click(self, event) -> None:
        if self._profile_values is None or self._profile_axes is None or event.inaxes is not self._profile_axes:
            return
        if event.xdata is None or event.ydata is None:
            return
        index = int(np.clip(round(event.xdata), 0, self._profile_values.size - 1))
        if len(self._profile_points) >= 2:
            self._profile_points.clear()
        self._profile_points.append(index)
        self._draw_profile_delta_overlay()

    def _draw_profile_delta_overlay(self) -> None:
        if self._profile_values is None or self._profile_axes is None:
            return
        for artist in self._profile_artists:
            artist.remove()
        self._profile_artists.clear()

        for point_index in self._profile_points:
            marker = self._profile_axes.scatter(
                [point_index],
                [self._profile_values[point_index]],
                color="#0284c7",
                s=42,
                zorder=4,
            )
            line = self._profile_axes.axvline(point_index, color="#0284c7", linestyle="--", linewidth=0.9, alpha=0.6)
            self._profile_artists.extend([marker, line])

        if len(self._profile_points) == 2:
            first, second = self._profile_points
            first_height = float(self._profile_values[first])
            second_height = float(self._profile_values[second])
            delta_height = second_height - first_height
            segment = self._profile_axes.plot(
                [first, second],
                [first_height, second_height],
                color="#0284c7",
                linewidth=1.4,
                zorder=3,
            )[0]
            annotation = self._profile_axes.text(
                0.99,
                0.98,
                f"点1={first}: {first_height:.3f} nm\n"
                f"点2={second}: {second_height:.3f} nm\n"
                f"ΔH={delta_height:.3f} nm，|ΔH|={abs(delta_height):.3f} nm",
                transform=self._profile_axes.transAxes,
                ha="right",
                va="top",
                color="#0f172a",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#0284c7", "alpha": 0.92},
            )
            self._profile_artists.extend([segment, annotation])
        self.draw_idle()


class Surface3DCanvas(QWidget):
    """基于 PyVista/VTK 的三维预览画布，替代 Matplotlib 3D 以提高交互流畅度。"""

    def __init__(self, *, render_enabled: bool = True) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._render_enabled = render_enabled
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._surface_shape = (2, 2)
        self.surface_controls = SurfaceDisplayControls(self._update_surface_display, self.reset_view)
        layout.addWidget(self.surface_controls)
        self._stack = QStackedLayout()
        layout.addLayout(self._stack)
        self._message_label = QLabel("请选择高度文件并开始分析。")
        self._message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._message_label.setWordWrap(True)
        self._message_label.setStyleSheet("color: #64748b; font-size: 12px;")
        self._plotter: QtInteractor | None = None
        self._last_display_bounds: tuple[float, float, float, float, float, float] | None = None
        self._closed = False
        self._surface_jobs = SurfaceJobs(self, self.show_message)
        self._stack.addWidget(self._message_label)
        self.show_message("请选择高度文件并开始分析。")

    def _ensure_plotter(self) -> QtInteractor:
        if self._plotter is None:
            self._plotter = QtInteractor(self, auto_update=False, multi_samples=0)
            self._stack.addWidget(self._plotter)
        return self._plotter

    def _update_surface_display(self) -> None:
        if self._plotter is not None and not self._closed:
            self.surface_controls.apply(self._plotter, self._surface_shape)
            self._render_if_visible()

    def reset_view(self) -> None:
        if self._plotter is not None and not self._closed:
            self._plotter.view_isometric(render=False)
            self._plotter.reset_camera(render=False)
            self._render_if_visible()

    def show_message(self, message: str) -> None:
        if self._plotter is not None:
            self._plotter.clear()
        self._surface_jobs.cancel()
        self._message_label.setText(message)
        self._stack.setCurrentWidget(self._message_label)

    def _render_if_visible(self) -> None:
        if self._plotter is None or self._closed or not self.isVisible():
            return
        try:
            self._plotter.render()
        except (AttributeError, RuntimeError):
            return

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._render_if_visible()

    def draw_surface(
        self,
        data: np.ndarray,
        title: str,
        z_limits: tuple[float, float] | None = None,
        *, _prepared=None,
    ) -> None:
        if self._closed:
            return
        if _prepared is None and data.size >= 65536 and self._render_enabled:
            snapshot = np.array(data, copy=True)
            self._message_label.setText("正在后台准备全分辨率三维表面…")
            self._stack.setCurrentWidget(self._message_label)
            self._surface_jobs.submit(lambda: prepare_surface(snapshot, z_limits, padded=True),
                                     lambda prepared: self.draw_surface(snapshot, title, z_limits, _prepared=prepared))
            return
        if _prepared is None:
            self._surface_jobs.cancel()
        if not np.isfinite(data).any():
            self.show_message("没有有效高度点可绘制。")
            return
        if self._plotter is not None:
            self._plotter.hide()
            self._plotter.setUpdatesEnabled(False)
        self._message_label.setText("正在渲染三维图...")
        self._stack.setCurrentWidget(self._message_label)
        if self.isVisible():
            self._message_label.repaint()

        prepared = _prepared if _prepared is not None else prepare_surface(data, z_limits, padded=True)
        display_values, x_coords, y_coords, z_bounds = prepared.values, prepared.x, prepared.y, prepared.bounds
        self._surface_shape = data.shape
        self._last_display_bounds = (
            float(x_coords[0]),
            float(x_coords[-1]),
            float(y_coords[0]),
            float(y_coords[-1]),
            float(z_bounds[0]),
            float(z_bounds[1]),
        )

        if not self._render_enabled:
            self._message_label.setText(title)
            self._stack.setCurrentWidget(self._message_label)
            return

        mesh = prepared.mesh
        if not mesh.n_cells:
            self.show_message("没有相邻有效高度点可构成表面。")
            if self._plotter is not None:
                self._plotter.setUpdatesEnabled(True)
            return

        plotter = self._ensure_plotter()
        plotter.suppress_rendering = True
        try:
            plotter.clear()
            configure_surface_scene(plotter)
            plotter.add_mesh(
                mesh,
                scalars="height",
                cmap=SURFACE_CMAP,
                smooth_shading=True,
                show_scalar_bar=True,
                scalar_bar_args=compact_scalar_bar(),
                clim=surface_color_limits(data),
            )
            plotter.scalar_bar.SetBarRatio(0.12)
            plotter.add_text(title, position="upper_edge", font_size=10, color="#e2e8f0")
            plotter.show_bounds(
                bounds=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
                axes_ranges=self._last_display_bounds,
                xtitle="X (pixels)",
                ytitle="Y (pixels)",
                ztitle="Height (nm)",
                grid="back",
                location="outer",
                all_edges=True,
                color="#cbd5e1",
                font_size=10,
                n_xlabels=5,
                n_ylabels=5,
                n_zlabels=5,
            )
            self.surface_controls.apply(plotter, self._surface_shape)
            plotter.view_isometric(render=False)
            plotter.reset_camera(render=False)
        finally:
            plotter.suppress_rendering = False
            plotter.setUpdatesEnabled(True)
        self._stack.setCurrentWidget(plotter)
        plotter.show()
        self._render_if_visible()

    def shutdown(self) -> None:
        self._surface_jobs.cancel()
        if not self._closed and self._plotter is not None:
            render_timer = getattr(self._plotter, "render_timer", None)
            if render_timer is not None:
                render_timer.stop()
            self._plotter.close()
            self._closed = True
        self._closed = True

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)


class StepSelectionCanvas(TabFigureCanvas):
    """台阶分析的三点点击与两区/三区矩形框选画布。"""

    points_changed = Signal(object)
    regions_changed = Signal(object)

    def __init__(self) -> None:
        self.figure = Figure(figsize=(8, 6), dpi=100, constrained_layout=True)
        self.axes = self.figure.add_subplot(111)
        super().__init__(self.figure)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._data: np.ndarray | None = None
        self._mode = "idle"
        self._points: list[tuple[int, int]] = []
        self._regions: list[tuple[int, int, int, int]] = []
        self._three_regions = False
        self._selector: RectangleSelector | None = None
        self._click_connection = self.mpl_connect("button_press_event", self._on_click)
        self.show_message("选择台阶高度文件和计算方法后，在此处进行交互选择。")

    @property
    def points(self) -> tuple[tuple[int, int], ...]:
        return tuple(self._points)

    @property
    def regions(self) -> tuple[tuple[int, int, int, int], ...]:
        return tuple(self._regions)

    def show_message(self, message: str) -> None:
        self.axes.clear()
        self.axes.axis("off")
        self.axes.text(0.5, 0.5, message, ha="center", va="center", color="#64748b", fontsize=12)
        self.draw_idle()

    def _draw_height_map(self, title: str) -> None:
        if self._data is None:
            return
        self.axes.clear()
        image = self.axes.imshow(self._data, cmap=SURFACE_CMAP, origin="upper", aspect="equal", interpolation="nearest",
                         vmin=surface_color_limits(self._data)[0], vmax=surface_color_limits(self._data)[1])
        self.axes.set_title(title)
        self.axes.set_xlabel("X（像素）")
        self.axes.set_ylabel("Y（像素）")
        apply_height_lighting(self, image)

    def start_point_selection(self, data: np.ndarray) -> None:
        self._disable_selector()
        self._data = np.asarray(data, dtype=np.float64)
        self._points.clear()
        self._regions.clear()
        self._mode = "points"
        self._draw_height_map("请依次点击三个同层、分布较开的非共线参考点")
        self.draw_idle()
        self.points_changed.emit(tuple())

    def _on_click(self, event) -> None:
        if (
            self._mode != "points"
            or self._data is None
            or event.inaxes is not self.axes
            or event.xdata is None
            or event.ydata is None
            or len(self._points) >= 3
        ):
            return
        col = int(np.clip(round(event.xdata), 0, self._data.shape[1] - 1))
        row = int(np.clip(round(event.ydata), 0, self._data.shape[0] - 1))
        if not np.isfinite(self._data[row, col]):
            return
        self._points.append((row, col))
        self.axes.plot(col, row, marker="o", markerfacecolor="none", markeredgecolor="white", markersize=9)
        self.axes.plot(col, row, marker="x", color="black", markersize=8)
        self.axes.text(col + 1, row + 1, str(len(self._points)), color="white", weight="bold")
        if len(self._points) == 3:
            self._mode = "idle"
            self.axes.set_title("三个参考点已选择，可开始台阶分析")
        self.draw_idle()
        self.points_changed.emit(tuple(self._points))

    def start_height_preview(self, data: np.ndarray, *, clear_points: bool = True) -> None:
        """不需要参考点的方法只显示高度，不接收三点点击。"""
        self._disable_selector()
        self._data = np.asarray(data, dtype=np.float64)
        if clear_points:
            self._points.clear()
        self._regions.clear()
        self._mode = 'idle'
        self._draw_height_map('高度数据已载入，可开始分析')
        self.draw_idle()

    def start_region_selection(self, data: np.ndarray, *, three_regions: bool = False) -> None:
        self._disable_selector()
        self._data = np.asarray(data, dtype=np.float64)
        self._regions.clear()
        self._three_regions = three_regions
        self._mode = "regions"
        self._draw_height_map("请依次框选参考区 A、参考区 B、测量区 C" if three_regions else "请框选区域一，然后框选区域二")
        self._selector = RectangleSelector(
            self.axes,
            self._on_rectangle,
            useblit=True,
            button=[1],
            minspanx=2,
            minspany=2,
            spancoords="data",
            interactive=True,
        )
        self.draw_idle()
        self.regions_changed.emit(tuple())

    def _on_rectangle(self, press_event, release_event) -> None:
        if (
            self._mode != "regions"
            or self._data is None
            or press_event.xdata is None
            or press_event.ydata is None
            or release_event.xdata is None
            or release_event.ydata is None
        ):
            return
        x0, x1 = sorted((press_event.xdata, release_event.xdata))
        y0, y1 = sorted((press_event.ydata, release_event.ydata))
        cols, rows = self._data.shape[1], self._data.shape[0]
        region = (max(0, int(np.floor(x0))), max(0, int(np.floor(y0))),
                  min(cols, int(np.ceil(x1)) + 1), min(rows, int(np.ceil(y1)) + 1))
        if region[0] >= region[2] or region[1] >= region[3]:
            return
        self._regions.append(region)
        labels = ('参考区 A', '参考区 B', '测量区 C') if self._three_regions else ('区域1', '区域2')
        color = ('#111827', '#ffffff', '#ffbf00')[len(self._regions)-1]
        self.axes.add_patch(
            Rectangle(
                (region[0], region[1]),
                region[2] - region[0],
                region[3] - region[1],
                fill=False,
                edgecolor=color,
                linewidth=2.0,
            )
        )
        self.axes.text(region[0] + 1, region[1] + 1, labels[len(self._regions)-1], color=color, weight="bold")
        if len(self._regions) >= len(labels):
            self._mode = "idle"
            self._disable_selector()
            self.axes.set_title("三区已选择：A、B 建立基准，C 计算高度" if self._three_regions else "两个测量区域已选择")
        else:
            self.axes.set_title(f"请继续框选{labels[len(self._regions)]}")
        self.draw_idle()
        self.regions_changed.emit(tuple(self._regions))

    def _disable_selector(self) -> None:
        # 导航工具持有 widgetlock 时矩形选区收不到拖拽事件；切换数据或选区时一并退出。
        if self.toolbar is not None:
            if self.toolbar.mode == 'pan/zoom':
                self.toolbar.pan()
            if self.toolbar.mode == 'zoom rect':
                self.toolbar.zoom()
        if self._selector is not None:
            self._selector.set_active(False)
            self._selector.disconnect_events()
            self._selector = None

    def shutdown(self) -> None:
        self._disable_selector()
        self.mpl_disconnect(self._click_connection)


def _build_canvas_tab(canvas: QWidget) -> QWidget:
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    if isinstance(canvas, FigureCanvasQTAgg):
        layout.addWidget(NavigationToolbar2QT(canvas, page))
    layout.addWidget(canvas, 1)
    return page


def _build_file_row(edit: QLineEdit, button: QPushButton) -> QWidget:
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    layout.addWidget(edit, 1)
    layout.addWidget(button, 0)
    return row


def _configure_profile_spinbox(spinbox: QSpinBox) -> None:
    spinbox.setRange(1, 1)
    spinbox.setAccelerated(True)
    spinbox.setKeyboardTracking(False)
    spinbox.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    spinbox.setMinimumWidth(112)
    spinbox.setMinimumHeight(32)
    spinbox.setToolTip("可直接输入行/列序号；按回车或移出焦点后更新轮廓。")


class _PlaneAnalysisWorker(QObject):
    """平面分析后台任务，避免大矩阵加载和拟合阻塞 GUI 线程。"""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, path: str, conversion_factor: float, options: SurfaceOptions) -> None:
        super().__init__()
        self._path = path
        self._conversion_factor = float(conversion_factor)
        self._options = options

    @Slot()
    def run(self) -> None:
        try:
            matrix = load_height_matrix(self._path, self._conversion_factor)
            self.finished.emit(analyze_plane(matrix, options=self._options))
        except Exception as exc:  # pragma: no cover - failure path is exercised through GUI state.
            self.failed.emit(str(exc))


class _StepAnalysisWorker(QObject):
    """台阶分析后台任务，执行参数快照指定的表面处理。"""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, matrix: np.ndarray, points: tuple[tuple[int, int], ...], options: SurfaceOptions) -> None:
        super().__init__()
        self._matrix = np.asarray(matrix, dtype=np.float64)
        self._points = tuple(points)
        self._options = options

    @Slot()
    def run(self) -> None:
        try:
            self.finished.emit(analyze_step(self._matrix, points=self._points, options=self._options))
        except Exception as exc:  # pragma: no cover - failure path is exercised through GUI state.
            self.failed.emit(str(exc))


class PlaneAnalysisPage(QFrame):
    """单个平面高度文件分析页面。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AnalysisPage")
        self._result: PlaneAnalysisResult | None = None
        self._rendered_tabs: set[int] = set()
        self._analysis_thread: QThread | None = None
        self._analysis_worker: _PlaneAnalysisWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.raw_surface_canvas = Surface3DCanvas()
        self.processed_surface_canvas = Surface3DCanvas()
        self.height_map_canvas = ResultFigureCanvas()
        self.profile_canvas = ResultFigureCanvas()
        self.tabs.addTab(_build_canvas_tab(self.raw_surface_canvas), "原始三维")
        self.tabs.addTab(_build_canvas_tab(self.processed_surface_canvas), "处理后三维")
        self.tabs.addTab(_build_canvas_tab(self.height_map_canvas), "二维高度图")
        self.tabs.addTab(_build_canvas_tab(self.profile_canvas), "一维轮廓")
        self.tabs.currentChanged.connect(self._render_current_tab)
        root.addWidget(self.tabs, 1)

        controls = QFrame()
        controls.setObjectName("AnalysisControlPanel")
        controls.setMinimumWidth(320)
        controls.setMaximumWidth(430)
        layout = QVBoxLayout(controls)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(SectionHeader("平面分析"))

        form = QFormLayout()
        form.setSpacing(8)
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("请选择平面高度 .txt 文件")
        self.choose_button = QPushButton("选择")
        self.choose_button.setAccessibleName("选择平面高度文件")
        self.choose_button.clicked.connect(self._choose_file)
        form.addRow("高度文件", _build_file_row(self.file_edit, self.choose_button))

        self.conversion_factor = QDoubleSpinBox()
        self.conversion_factor.setDecimals(6)
        self.conversion_factor.setRange(-1_000_000.0, 1_000_000.0)
        self.conversion_factor.setValue(1.0)
        self.conversion_factor.setSuffix(" nm/单位")
        form.addRow("换算系数", self.conversion_factor)

        self.surface_controls = SurfaceControls()
        form.addRow(self.surface_controls)

        self.profile_combo = QComboBox()
        self.profile_combo.addItem("行轮廓", "row")
        self.profile_combo.addItem("列轮廓", "column")
        self.profile_combo.currentIndexChanged.connect(self._refresh_profile_limits)
        form.addRow("轮廓方向", self.profile_combo)
        self.profile_index = QSpinBox()
        _configure_profile_spinbox(self.profile_index)
        self.profile_index.valueChanged.connect(self._draw_profile)
        form.addRow("轮廓序号", self.profile_index)
        layout.addLayout(form)

        self.analyze_button = QPushButton("开始平面分析")
        self.analyze_button.setObjectName("PrimaryButton")
        self.analyze_button.setAccessibleName("开始平面分析")
        self.analyze_button.clicked.connect(self._run_analysis)
        layout.addWidget(self.analyze_button)

        self.export_button = QPushButton("导出处理后高度数据")
        self.export_button.setAccessibleName("导出平面分析高度数据")
        self.export_button.setToolTip("导出完整高度矩阵（nm），缺失点保留 NaN。")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export_height_data)
        layout.addWidget(self.export_button)

        self.region_panel = PlaneRegionPanel(self.height_map_canvas, lambda: self.tabs.setCurrentIndex(2))
        layout.addWidget(self.region_panel)

        self.status_label = QLabel("等待选择平面高度文件。")
        self.status_label.setObjectName("AnalysisStatus")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        layout.addWidget(SectionHeader("分析指标", "数值与图表同步使用处理后的单个平面数据。"))
        self.metrics = QPlainTextEdit()
        self.metrics.setReadOnly(True)
        self.metrics.setPlaceholderText("分析完成后显示高度范围、标准差和拟合参数。")
        layout.addWidget(self.metrics, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(408)
        scroll.setWidget(controls)
        root.addWidget(scroll, 0)
        self.surface_controls.changed.connect(self._invalidate_parameters)
        self.file_edit.textChanged.connect(self._invalidate_parameters)
        self.conversion_factor.valueChanged.connect(self._invalidate_parameters)

    def _invalidate_parameters(self) -> None:
        self.region_panel.set_source(None)
        self._result = None
        self.export_button.setEnabled(False)
        self._rendered_tabs.clear()
        self.metrics.clear()
        self.status_label.setText("输入或参数已改变，请重新分析。")

    def _export_height_data(self) -> None:
        """保存最终分析矩阵，保持行列、纳米单位和无效点不变。"""
        if self._result is None or self._analysis_thread is not None:
            return
        source = Path(self.file_edit.text().strip())
        suggested = source.with_name(source.stem + "_processed_nm.txt")
        path, _ = QFileDialog.getSaveFileName(
            self, "导出平面分析高度数据（nm）", str(suggested), "Text Files (*.txt)"
        )
        if not path:
            return
        try:
            np.savetxt(path, self._result.processed, fmt="%.18e", delimiter="\t")
        except OSError as exc:
            QMessageBox.critical(self, "导出失败", f"无法保存高度数据：{exc}")
            return
        self.status_label.setText(f"已导出处理后高度数据（nm）：{path}")

    def _choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择平面高度文件", "", "Text Files (*.txt);;All Files (*)")
        if path:
            self.file_edit.setText(path)
            self.status_label.setText("文件已选择，可开始平面分析。")

    def _run_analysis(self) -> None:
        if self._analysis_thread is not None:
            return
        try:
            options = self.surface_controls.options()
        except ValueError as exc:
            self._handle_analysis_failed(str(exc))
            return
        self.surface_controls.setEnabled(False)
        self.export_button.setEnabled(False)
        self.region_panel.set_source(None)
        self._result = None
        self.file_edit.setEnabled(False)
        self.choose_button.setEnabled(False)
        self.conversion_factor.setEnabled(False)
        self.analyze_button.setEnabled(False)
        self.status_label.setText("正在后台执行平面分析，界面可继续响应。")
        self._analysis_thread = QThread(self)
        self._analysis_worker = _PlaneAnalysisWorker(
            self.file_edit.text().strip(),
            self.conversion_factor.value(),
            options,
        )
        self._analysis_worker.moveToThread(self._analysis_thread)
        self._analysis_thread.started.connect(self._analysis_worker.run)
        self._analysis_worker.finished.connect(self._handle_analysis_finished)
        self._analysis_worker.failed.connect(self._handle_analysis_failed)
        self._analysis_worker.finished.connect(self._analysis_thread.quit)
        self._analysis_worker.failed.connect(self._analysis_thread.quit)
        self._analysis_worker.finished.connect(self._analysis_worker.deleteLater)
        self._analysis_worker.failed.connect(self._analysis_worker.deleteLater)
        self._analysis_thread.finished.connect(self._finalize_analysis_thread)
        self._analysis_thread.finished.connect(self._analysis_thread.deleteLater)
        self._analysis_thread.start()

    def _handle_analysis_finished(self, result: object) -> None:
        self.region_panel.set_source(None)
        self._result = result if isinstance(result, PlaneAnalysisResult) else None
        if self._result is None:
            self._handle_analysis_failed("平面分析返回了无效结果。")
            return
        self.surface_controls.show_resolved_options(self._result.options)
        self._rendered_tabs.clear()
        self._refresh_profile_limits()
        self._update_metrics()
        self.tabs.setCurrentIndex(2)
        self._render_current_tab(2)
        self.region_panel.set_source(self._result.processed)
        self.status_label.setText("平面分析完成。二维图已显示，三维图点击对应标签页后按需渲染。")

    def _handle_analysis_failed(self, message: str) -> None:
        self.status_label.setText(f"分析失败：{message} 请检查文件和参数后重试。")
        QMessageBox.critical(self, "平面分析失败", f"{message}\n\n请检查高度文件格式和校准参数。")

    def _finalize_analysis_thread(self) -> None:
        self.surface_controls.setEnabled(True)
        self.file_edit.setEnabled(True)
        self.choose_button.setEnabled(True)
        self.conversion_factor.setEnabled(True)
        self._analysis_thread = None
        self._analysis_worker = None
        self.analyze_button.setEnabled(True)
        self.export_button.setEnabled(self._result is not None)

    def _refresh_profile_limits(self) -> None:
        if self._result is None:
            return
        orientation = str(self.profile_combo.currentData())
        maximum = self._result.processed.shape[1] if orientation == "column" else self._result.processed.shape[0]
        self.profile_index.blockSignals(True)
        self.profile_index.setRange(1, maximum)
        self.profile_index.setValue(maximum // 2 + 1)
        self.profile_index.blockSignals(False)
        self._draw_profile()

    def _draw_profile(self) -> None:
        if self._result is None:
            return
        self._rendered_tabs.discard(3)
        if self.tabs.currentIndex() == 3:
            self._render_current_tab(3)

    def _render_current_tab(self, index: int) -> None:
        if self._result is None or index in self._rendered_tabs:
            return
        if index == 0:
            self.raw_surface_canvas.draw_surface(self._result.original, "原始三维表面形貌")
        elif index == 1:
            self.processed_surface_canvas.draw_surface(
                self._result.processed,
                "处理后三维形貌",
            )
        elif index == 2:
            self.height_map_canvas.draw_height_map(self._result.processed, "处理后二维高度图")
        elif index == 3:
            self.profile_canvas.draw_profile(
                self._result.processed,
                str(self.profile_combo.currentData()),
                self.profile_index.value() - 1,
            )
        else:
            return
        self._rendered_tabs.add(index)

    def _update_metrics(self) -> None:
        if self._result is None:
            return
        stats = self._result.stats
        coefficients = ", ".join(f"{value:.6f}" for value in self._result.coefficients)
        self.metrics.setPlainText(
            "\n".join(
                (
                    f"文件：{Path(self.file_edit.text()).name}",
                    f"校准方法：{self._result.method}",
                    f"高度范围：{stats['height_range']:.6f} nm",
                    f"最大高度：{stats['maximum']:.6f} nm",
                    f"最小高度：{stats['minimum']:.6f} nm",
                    f"平均高度：{stats['mean']:.6f} nm",
                    f"标准差：{stats['std']:.6f} nm",
                    f"Sa：{stats['sa']:.6f} nm",
                    f"Sq：{stats['sq']:.6f} nm",
                    f"PV：{stats['pv']:.6f} nm",
                    f"有效点：{int(stats['valid_count'])}（{stats['valid_ratio']:.2%}）",
                    f"排除尖峰点：{self._result.outlier_count}",
                    'Sa/Sq 相对处理后零基准；未自动减均值，不代表完整 ISO 25178 评价。',
                    f"拟合参数：{coefficients}",
                )
            )
        )

    def shutdown(self) -> None:
        if self._analysis_thread is not None:
            self.status_label.setText('分析仍在运行，请等待完成后再关闭窗口。')
            return
        self.region_panel.shutdown()
        for canvas in (self.raw_surface_canvas, self.processed_surface_canvas):
            if hasattr(canvas, "shutdown"):
                canvas.shutdown()

    def closeEvent(self, event) -> None:
        if self._analysis_thread is not None:
            self.status_label.setText('分析仍在运行，请等待完成后再关闭窗口。')
            event.ignore()
            return
        self.shutdown()
        super().closeEvent(event)


class StepAnalysisPage(QFrame):
    """单个台阶高度文件分析页面。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AnalysisPage")
        self._matrix: np.ndarray | None = None
        self._result: StepAnalysisResult | None = None
        self._measurement: StepMeasurement | ThreeRegionMeasurement | None = None
        self._region_report: StepRegionReport | ThreeRegionReport | None = None
        self._region_source: StepAnalysisResult | None = None
        self._region_mode: Literal['idle', 'leveling', 'two', 'three'] = 'idle'
        self._rendered_tabs: set[int] = set()
        self._analysis_thread: QThread | None = None
        self._analysis_worker: _StepAnalysisWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        self.selection_canvas = StepSelectionCanvas()
        self.raw_surface_canvas = Surface3DCanvas()
        self.layer_map_canvas = ResultFigureCanvas()
        self.processed_surface_canvas = Surface3DCanvas()
        self.layer_std_canvas = ResultFigureCanvas()
        self.profile_canvas = ResultFigureCanvas()
        selection_tab = _build_canvas_tab(self.selection_canvas)
        self.selection_toolbar = selection_tab.findChild(NavigationToolbar2QT)
        self.rotate_button = QPushButton('顺时针旋转 90°')
        self.rotate_button.setAccessibleName('顺时针旋转高度数据90度')
        self.rotate_button.setToolTip('旋转高度数据；清空旧选点、区域和分析结果，后续处理使用旋转后的坐标。')
        self.rotate_button.setEnabled(False)
        self.rotate_button.clicked.connect(self._rotate_height)
        self.selection_toolbar.addSeparator()
        self.selection_toolbar.addWidget(self.rotate_button)
        self.tabs.addTab(selection_tab, "交互选择")
        self.tabs.addTab(_build_canvas_tab(self.raw_surface_canvas), "原始三维")
        self.tabs.addTab(_build_canvas_tab(self.layer_map_canvas), "分层结果")
        self.tabs.addTab(_build_canvas_tab(self.processed_surface_canvas), "处理后三维")
        self.tabs.addTab(_build_canvas_tab(self.layer_std_canvas), "分层标准差")
        self.tabs.addTab(_build_canvas_tab(self.profile_canvas), "一维轮廓")
        self.tabs.currentChanged.connect(self._render_current_tab)
        root.addWidget(self.tabs, 1)

        controls = QFrame()
        controls.setObjectName("AnalysisControlPanel")
        controls.setMinimumWidth(328)
        controls.setMaximumWidth(430)
        layout = QVBoxLayout(controls)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(SectionHeader("台阶分析"))

        form = QFormLayout()
        form.setSpacing(8)
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("请选择台阶高度 .txt 文件")
        self.file_edit.textChanged.connect(self._invalidate_input)
        self.choose_button = QPushButton("选择")
        self.choose_button.setAccessibleName("选择台阶高度文件")
        self.choose_button.clicked.connect(self._choose_file)
        form.addRow("高度文件", _build_file_row(self.file_edit, self.choose_button))

        self.conversion_factor = QDoubleSpinBox()
        self.conversion_factor.setDecimals(6)
        self.conversion_factor.setRange(-1_000_000.0, 1_000_000.0)
        self.conversion_factor.setValue(1.0)
        self.conversion_factor.setSuffix(" nm/单位")
        self.conversion_factor.valueChanged.connect(lambda _value: self._invalidate_input())
        form.addRow("换算系数", self.conversion_factor)

        self.surface_controls = SurfaceControls(step=True)
        form.addRow(self.surface_controls)
        self._controls_form = form
        self.region_reference = QComboBox()
        self.region_reference.addItem('各平台均值面', 'mean')
        self.region_reference.addItem('处理后共同零基准', 'zero')
        self.region_reference.addItem('各平台独立拟合平面', 'plane')
        self.region_reference.setToolTip('仅改变平台 Sa/Sq/PV 的参考面；台阶高度始终使用处理后区域均值差。')
        self.region_reference.currentIndexChanged.connect(self._reference_changed)
        form.addRow('平台指标参考面', self.region_reference)
        self.method_notice = QLabel()
        self.method_notice.setWordWrap(True)
        form.addRow(self.method_notice)

        self.profile_combo = QComboBox()
        self.profile_combo.addItem("行轮廓", "row")
        self.profile_combo.addItem("列轮廓", "column")
        self.profile_combo.currentIndexChanged.connect(self._refresh_profile_limits)
        form.addRow("轮廓方向", self.profile_combo)
        self.profile_index = QSpinBox()
        _configure_profile_spinbox(self.profile_index)
        self.profile_index.valueChanged.connect(self._draw_profile)
        form.addRow("轮廓序号", self.profile_index)
        layout.addLayout(form)

        self.load_button = QPushButton("载入高度数据")
        self.load_button.setObjectName("SecondaryButton")
        self.load_button.clicked.connect(self._load_for_selection)
        layout.addWidget(self.load_button)

        self.analyze_button = QPushButton("开始台阶分析")
        self.analyze_button.setObjectName("PrimaryButton")
        self.analyze_button.setAccessibleName("开始台阶分析")
        self.analyze_button.setEnabled(False)
        self.analyze_button.clicked.connect(self._run_analysis)
        layout.addWidget(self.analyze_button)

        reset_row = QHBoxLayout()
        region_row = QHBoxLayout()
        self.two_regions_button = QPushButton('两区分析')
        self.three_regions_button = QPushButton('三区分析')
        self.two_regions_button.setAccessibleName('两区分析')
        self.three_regions_button.setAccessibleName('三区分析')
        self.two_regions_button.setToolTip('在处理后的高度图上选择两个区域，计算均值高度差。')
        self.three_regions_button.setToolTip('A、B 为同层参考区，C 为测量区；独立计算，不改变主调平结果。')
        self.two_regions_button.clicked.connect(lambda: self._start_region_analysis(False))
        self.three_regions_button.clicked.connect(lambda: self._start_region_analysis(True))
        region_row.addWidget(self.two_regions_button)
        region_row.addWidget(self.three_regions_button)
        layout.addLayout(region_row)
        self.export_button = QPushButton('导出调平后高度数据')
        self.export_button.setAccessibleName('导出调平后高度数据')
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export_report)
        layout.addWidget(self.export_button)
        self.reset_points_button = QPushButton("重选三点")
        self.reset_points_button.clicked.connect(self._reset_points)
        self.reset_regions_button = QPushButton("重选区域")
        self.reset_regions_button.clicked.connect(self._reset_regions)
        self.reset_regions_button.setEnabled(False)
        reset_row.addWidget(self.reset_points_button)
        reset_row.addWidget(self.reset_regions_button)
        layout.addLayout(reset_row)

        self.status_label = QLabel("等待选择台阶高度文件。")
        self.status_label.setObjectName("AnalysisStatus")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        layout.addWidget(SectionHeader("台阶测量结果"))
        self.metrics = QPlainTextEdit()
        self.metrics.setReadOnly(True)
        self.metrics.setPlaceholderText("处理结果和区域测量指标将在此显示。")
        layout.addWidget(self.metrics, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(408)
        scroll.setWidget(controls)
        root.addWidget(scroll, 0)

        self.surface_controls.changed.connect(self._processing_changed)
        self.selection_canvas.points_changed.connect(self._on_points_changed)
        self.selection_canvas.regions_changed.connect(self._on_regions_changed)
        self._sync_method_controls()
        self._sync_step_actions()

    def _sync_method_controls(self) -> None:
        """只显示当前台阶方法使用的步骤与参考面选项。"""
        three_regions = self.surface_controls.remove.currentData() == 'Three Regions'
        self.reset_points_button.setVisible(self.surface_controls.remove.currentData() == 'Three Points')
        self._controls_form.setRowVisible(self.region_reference, self._region_mode == 'two')
        self.method_notice.setText(
            '三区调平：A、B 为同层参考区，联合拟合参考面；C 标记测量区。调平完成后，可单独点击两区分析或三区分析。'
            if three_regions else
            '处理完成后，点击两区分析或三区分析独立测量。三区使用 A、B 同层参考面计算 C 的相对高度；请避开边缘与补洞点。')

    def _sync_step_actions(self) -> None:
        """区域测量与导出只依赖调平完成状态，不依赖测量报告。"""
        idle = self._analysis_thread is None
        ready = idle and self._result is not None and self._region_mode != 'leveling'
        self.rotate_button.setEnabled(idle and self._matrix is not None)
        self.two_regions_button.setEnabled(ready)
        self.three_regions_button.setEnabled(ready)
        self.export_button.setEnabled(ready)
        self.reset_regions_button.setEnabled(idle and self._result is not None and self._region_mode != 'idle')

    def _rotate_height(self) -> None:
        if self._matrix is None or self._analysis_thread is not None:
            return
        # 90° 旋转只重排实测像素，不插值；NaN 有效域随高度一起旋转。
        self._matrix = np.rot90(self._matrix, k=-1).copy()
        self.selection_canvas.start_height_preview(self._matrix)
        self.selection_toolbar.update()
        self._processing_changed()
        self.tabs.setCurrentIndex(0)
        hint = '请重新选择三个参考点。' if self.surface_controls.remove.currentData() == 'Three Points' else '请重新开始台阶分析。'
        self.status_label.setText(f'高度数据已顺时针旋转 90°，后续处理使用当前方向。{hint}')

    def _choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择台阶高度文件", "", "Text Files (*.txt);;All Files (*)")
        if path:
            self.file_edit.setText(path)
            self._load_for_selection()

    def _invalidate_input(self) -> None:
        self._matrix = None
        self._region_mode = 'idle'
        self._region_source = None
        self._result = None
        self._measurement = None
        self._region_report = None
        self.export_button.setEnabled(False)
        self.metrics.clear()
        self.analyze_button.setEnabled(False)
        self.reset_regions_button.setEnabled(False)
        self.selection_canvas._disable_selector()
        self.selection_canvas._points.clear()
        self.selection_canvas._regions.clear()
        self.selection_canvas._mode = 'idle'
        self.selection_canvas.show_message('请载入高度数据。')
        self._rendered_tabs.clear()
        self._show_result_placeholders('请载入高度数据并开始分析。')
        self._sync_step_actions()
        self._sync_method_controls()

    def _load_for_selection(self) -> None:
        self._invalidate_input()
        try:
            self._matrix = load_height_matrix(self.file_edit.text().strip(), self.conversion_factor.value())
            self._result = None
            self._measurement = None
            self._rendered_tabs.clear()
            if self.surface_controls.remove.currentData() == 'Three Points':
                self.selection_canvas.start_point_selection(self._matrix)
            else:
                self.selection_canvas.start_height_preview(self._matrix)
            self.tabs.setCurrentIndex(0)
            self.status_label.setText("请在图中依次点击三个同层、分布较开的非共线参考点。")
            self.metrics.clear()
            self._show_result_placeholders("开始分析后显示结果。")
            self._processing_changed()
            if self.surface_controls.remove.currentData() != "Three Points":
                self.status_label.setText("高度数据已载入，可旋转数据或开始台阶分析。")
        except Exception as exc:
            self.status_label.setText(f"载入失败：{exc} 请检查文件后重试。")
            QMessageBox.critical(self, "台阶文件载入失败", f"{exc}\n\n请确认文件为规则二维数值矩阵。")

    def _processing_changed(self) -> None:
        self._result = None
        self._region_mode = 'idle'
        self._region_source = None
        self._measurement = None
        self._region_report = None
        self.export_button.setEnabled(False)
        self.metrics.clear()
        self.reset_regions_button.setEnabled(False)
        needs_points = self.surface_controls.remove.currentData() == 'Three Points'
        self._sync_method_controls()
        if needs_points and self._matrix is not None and len(self.selection_canvas.points) < 3:
            if self.selection_canvas._mode != 'points':
                self.selection_canvas.start_point_selection(self._matrix)
        if not needs_points and self._matrix is not None:
            self.selection_canvas.start_height_preview(self._matrix)
        if needs_points and self._matrix is not None and len(self.selection_canvas.points) == 3 and self.selection_canvas.regions:
            self.selection_canvas.start_height_preview(self._matrix, clear_points=False)
        self.reset_points_button.setEnabled(needs_points and self._matrix is not None)
        self.analyze_button.setEnabled(self._matrix is not None and
                                      (not needs_points or len(self.selection_canvas.points) == 3))
        self._rendered_tabs.clear()
        self._show_result_placeholders('处理参数或数据已改变，请重新开始分析。')
        self._sync_step_actions()

    def _on_points_changed(self, points: tuple[tuple[int, int], ...]) -> None:
        self._processing_changed()
        if len(points) < 3 and self._matrix is not None:
            self.status_label.setText(f"已选择 {len(points)}/3 个参考点。")
        elif len(points) == 3:
            self.status_label.setText("三个参考点已选择，可开始台阶分析。")

    def _run_analysis(self) -> None:
        if self._matrix is None or self._analysis_thread is not None or (self.surface_controls.remove.currentData() == 'Three Points' and len(self.selection_canvas.points) != 3):
            return
        try:
            options = self.surface_controls.options()
        except ValueError as exc:
            self._handle_analysis_failed(str(exc))
            return
        self.load_button.setEnabled(False)
        self.selection_canvas.setEnabled(False)
        self.reset_points_button.setEnabled(False)
        self.reset_regions_button.setEnabled(False)
        self.surface_controls.setEnabled(False)
        self.file_edit.setEnabled(False)
        self.choose_button.setEnabled(False)
        self.conversion_factor.setEnabled(False)
        self.analyze_button.setEnabled(False)
        self.status_label.setText("正在后台执行台阶分析，界面可继续响应。")
        self._result = None
        self._measurement = None
        self._region_report = None
        self._region_source = None
        self._region_mode = 'idle'
        self.export_button.setEnabled(False)
        self.metrics.clear()
        self._analysis_thread = QThread(self)
        self._sync_step_actions()
        self._analysis_worker = _StepAnalysisWorker(
            self._matrix,
            self.selection_canvas.points,
            options,
        )
        self._analysis_worker.moveToThread(self._analysis_thread)
        self._analysis_thread.started.connect(self._analysis_worker.run)
        self._analysis_worker.finished.connect(self._handle_analysis_finished)
        self._analysis_worker.failed.connect(self._handle_analysis_failed)
        self._analysis_worker.finished.connect(self._analysis_thread.quit)
        self._analysis_worker.failed.connect(self._analysis_thread.quit)
        self._analysis_worker.finished.connect(self._analysis_worker.deleteLater)
        self._analysis_worker.failed.connect(self._analysis_worker.deleteLater)
        self._analysis_thread.finished.connect(self._finalize_analysis_thread)
        self._analysis_thread.finished.connect(self._analysis_thread.deleteLater)
        self._analysis_thread.start()

    def _handle_analysis_finished(self, result: object) -> None:
        self._result = result if isinstance(result, StepAnalysisResult) else None
        if self._result is None:
            self._handle_analysis_failed("台阶分析返回了无效结果。")
            return
        self.surface_controls.show_resolved_options(self._result.options)
        self._measurement = None
        self._rendered_tabs.clear()
        self._refresh_profile_limits()
        self._region_source = self._result
        three_regions = self.surface_controls.remove.currentData() == 'Three Regions'
        self._region_mode = 'leveling' if three_regions else 'idle'
        if three_regions:
            self.selection_canvas.start_region_selection(self._result.processed, three_regions=True)
        else:
            self.selection_canvas.start_height_preview(self._result.processed, clear_points=False)
            self.selection_canvas.axes.set_title('处理完成，可选择两区分析或三区分析')
            self.selection_canvas.draw_idle()
        self._region_report = None
        self._sync_step_actions()
        self._sync_method_controls()
        self._update_metrics()
        self.tabs.setCurrentIndex(0)
        self.status_label.setText("预处理完成，请依次框选 A、B 同层参考区和 C 测量区以完成三区调平。" if three_regions else
                                  "处理完成。可导出高度数据，或点击两区分析 / 三区分析独立测量。")

    def _handle_analysis_failed(self, message: str) -> None:
        self._result = None
        self._region_mode = 'idle'
        self._region_source = None
        self._measurement = None
        self._region_report = None
        self.export_button.setEnabled(False)
        self.metrics.clear()
        hint = ('请检查三个同层且不共线的有效参考点及处理参数。'
                if self.surface_controls.remove.currentData() == 'Three Points'
                else '请检查有效数据范围、裁剪和滤波参数后重试。')
        self.status_label.setText(f"分析失败：{message} {hint}")
        QMessageBox.critical(self, "台阶分析失败", f"{message}\n\n{hint}")

    def _finalize_analysis_thread(self) -> None:
        self.load_button.setEnabled(True)
        self.selection_canvas.setEnabled(True)
        self.reset_points_button.setEnabled(self.surface_controls.remove.currentData() == "Three Points")
        self.surface_controls.setEnabled(True)
        self.file_edit.setEnabled(True)
        self.choose_button.setEnabled(True)
        self.conversion_factor.setEnabled(True)
        self._analysis_thread = None
        self._analysis_worker = None
        self.analyze_button.setEnabled(self._matrix is not None and (self.surface_controls.remove.currentData() != 'Three Points' or len(self.selection_canvas.points) == 3))
        self._sync_step_actions()

    def _start_region_analysis(self, three_regions: bool) -> None:
        if self._result is None or self._analysis_thread is not None or self._region_mode == 'leveling':
            return
        self._region_source = self._result
        self._region_mode = 'three' if three_regions else 'two'
        self._reset_regions()

    def _on_regions_changed(self, regions: tuple[tuple[int, int, int, int], ...]) -> None:
        if self._result is None or self._region_mode == 'idle':
            return
        self._measurement = None
        self._region_report = None
        self._update_metrics()
        three_regions = self._region_mode in ('leveling', 'three')
        if len(regions) < (3 if three_regions else 2):
            if three_regions:
                self.status_label.setText(f"已选择 {len(regions)}/3 个区域，请继续框选{('参考区 A', '参考区 B', '测量区 C')[len(regions)]}。")
                return
            if len(regions) == 1:
                self.status_label.setText("区域一已选择，请继续框选区域二。")
            return
        try:
            if three_regions:
                if self._region_source is None:
                    raise ValueError('请重新开始三区分析后框选区域。')
                corrected, report = evaluate_three_regions(self._region_source, regions)
                if self._region_mode == 'leveling':
                    # 调平更新主数据；独立三区分析只生成报告，不能悄悄替换后续导出的高度。
                    self._result = corrected
                    self._region_source = corrected
                    self._region_mode = 'idle'
                    self._rendered_tabs.clear()
                    self.selection_canvas.start_height_preview(corrected.processed)
                    self.selection_canvas.axes.set_title('三区调平完成，可选择两区分析或三区分析')
                    self.selection_canvas.draw_idle()
                    self._sync_step_actions()
                    self._sync_method_controls()
                    self._update_metrics()
                    self.status_label.setText('三区调平完成。可导出高度数据，或单独点击两区分析 / 三区分析。')
                    return
                self._region_report = report
                self._measurement = report.measurement
                self._update_metrics()
            else:
                self._measurement = compute_step_height(self._result.processed, regions[0], regions[1])
                self._reference_changed()
            self._draw_profile()
            if self._region_report is not None:
                self.status_label.setText("三区分析完成：A、B 联合参考面和 C 相对高度已计算；主调平数据保持不变。" if three_regions else
                                          "两个区域已选择，台阶高度差和平台指标已计算。")
            self.tabs.setCurrentIndex(2)
        except ValueError as exc:
            self.status_label.setText(f"区域计算失败：{exc} 请重新框选。")
            hint = '请重新框选两个同层参考区 A、B 和测量区 C。' if three_regions else '请重新框选两个有效矩形区域。'
            QMessageBox.critical(self, "区域计算失败", f"{exc}\n\n{hint}")

    def _reset_points(self) -> None:
        if self._matrix is not None:
            self._result = None
            self._measurement = None
            self._region_report = None
            self.export_button.setEnabled(False)
            self.metrics.clear()
            self.selection_canvas.start_point_selection(self._matrix)
            self.tabs.setCurrentIndex(0)
            self.reset_regions_button.setEnabled(False)
            self._rendered_tabs.clear()
            self._show_result_placeholders("重新选择三个参考点后显示结果。")

    def _reset_regions(self) -> None:
        if self._result is not None and self._region_mode != 'idle' and self._analysis_thread is None:
            self._measurement = None
            self._region_report = None
            three_regions = self._region_mode in ('leveling', 'three')
            self.selection_canvas.start_region_selection(self._result.processed, three_regions=three_regions)
            self.tabs.setCurrentIndex(0)
            self.status_label.setText("请重新框选参考区 A、参考区 B、测量区 C。" if three_regions else "请重新框选区域一和区域二。")
            self._update_metrics()
            self._draw_profile()
            self._sync_step_actions()
            self._sync_method_controls()

    def _reference_changed(self) -> None:
        if self._region_mode != 'two':
            return
        self._region_report = None
        if self._result is not None and self._measurement is not None:
            try:
                self._region_report = evaluate_regions(self._result.processed, self._measurement,
                                                       self.region_reference.currentData())
            except ValueError as exc:
                self.status_label.setText(f'平台指标无法计算：{exc}')
        self._update_metrics()

    def _export_report(self) -> None:
        if self._result is None or self._analysis_thread is not None or self._region_mode == 'leveling':
            return
        source = Path(self.file_edit.text().strip())
        default_path = source.with_name(f'{source.stem}_leveled.txt') if source.name else Path('step_leveled.txt')
        path, _ = QFileDialog.getSaveFileName(self, '导出调平后高度数据', str(default_path), 'Text Files (*.txt)')
        if not path:
            return
        try:
            np.savetxt(path, self._result.processed, fmt='%.18e', delimiter='\t')
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, '导出失败', str(exc))
            return
        self.status_label.setText(f'已导出调平后高度矩阵（nm，无效点为 NaN）：{path}')

    def _refresh_profile_limits(self) -> None:
        if self._result is None:
            return
        orientation = str(self.profile_combo.currentData())
        maximum = self._result.processed.shape[1] if orientation == "column" else self._result.processed.shape[0]
        self.profile_index.blockSignals(True)
        self.profile_index.setRange(1, maximum)
        self.profile_index.setValue(maximum // 2 + 1)
        self.profile_index.blockSignals(False)
        self._draw_profile()

    def _draw_profile(self) -> None:
        if self._result is None:
            return
        self._rendered_tabs.discard(5)
        if self.tabs.currentIndex() == 5:
            self._render_current_tab(5)

    def _render_current_tab(self, index: int) -> None:
        if self._result is None or index == 0 or index in self._rendered_tabs:
            return
        if index == 1:
            self.raw_surface_canvas.draw_surface(self._result.original, "原始三维表面形貌")
        elif index == 2:
            self.layer_map_canvas.draw_layer_map(self._result)
        elif index == 3:
            title = "处理后三维形貌"
            self.processed_surface_canvas.draw_surface(self._result.processed, title)
        elif index == 4:
            self.layer_std_canvas.draw_layer_std(self._result)
        elif index == 5:
            # 三区报告采用独立参考面，不能把该高度标成主数据轮廓上的均值差。
            step_height = self._measurement.step_height if isinstance(self._measurement, StepMeasurement) else None
            self.profile_canvas.draw_profile(
                self._result.processed,
                str(self.profile_combo.currentData()),
                self.profile_index.value() - 1,
                step_height=step_height,
            )
        else:
            return
        self._rendered_tabs.add(index)

    def _show_result_placeholders(self, message: str) -> None:
        for canvas in (
            self.raw_surface_canvas,
            self.layer_map_canvas,
            self.processed_surface_canvas,
            self.layer_std_canvas,
            self.profile_canvas,
        ):
            canvas.show_message(message)

    def _update_metrics(self) -> None:
        if self._result is None:
            return
        low = self._result.layer_stats["low"]
        high = self._result.layer_stats["high"]
        lines = [
            f"文件：{Path(self.file_edit.text()).name}",
            f"形状去除：{self.surface_controls.remove.currentText()}",
            f"分割阈值：{self._result.threshold:.6f} nm",

            f"下表面标准差：{low['std']:.6f} nm",
            f"上表面标准差：{high['std']:.6f} nm",
            f"下表面面积占比：{low['area_ratio'] * 100:.2f}%",
            f"上表面面积占比：{high['area_ratio'] * 100:.2f}%",
            f"排除尖峰点：{self._result.noise_count}",
        ]
        match self._measurement:
            case None:
                notices = {
                    'idle': '区域分析：点击两区分析或三区分析独立测量。',
                    'leveling': '三区调平：等待框选 A、B 同层参考区和 C 测量区。',
                    'two': '区域高度差：等待框选两个区域。',
                    'three': '三区台阶高度：等待框选参考区 A、B 和测量区 C。',
                }
                lines.append(notices[self._region_mode])
            case ThreeRegionMeasurement():
                if isinstance(self._region_report, ThreeRegionReport):
                    lines.extend(three_region_metric_lines(self._region_report))
            case StepMeasurement():
                lines.extend((
                    f"区域一平均高度：{self._measurement.region_one_mean:.6f} nm",
                    f"区域二平均高度：{self._measurement.region_two_mean:.6f} nm",
                    f"台阶平均高度差：{self._measurement.step_height:.6f} nm（区域一 - 区域二）",
                ))
            case unreachable:
                assert_never(unreachable)
        stats = surface_stats(self._result.processed)
        if self._result.options is not None and self._result.options.remove == 'Zernike Fringe':
            lines.append('Fringe 系数（nm，非 RMS 归一）：'+', '.join(
                f'Z{index}={value:.6f}' for index, value in enumerate(self._result.coefficients, 1)))
        if isinstance(self._region_report, StepRegionReport):
            lines.append(f'平台指标参考面：{self.region_reference.currentText()}（不改变台阶高度差）')
            for name, region in (('平台一', self._region_report.region_one), ('平台二', self._region_report.region_two)):
                lines.extend([f'{name} Sa：{region.sa:.6f} nm', f'{name} Sq：{region.sq:.6f} nm',
                              f'{name} PV：{region.pv:.6f} nm',
                              f'{name}有效点：{region.valid_count}（{region.valid_ratio:.2%}）'])
        elif self._measurement is not None and self._region_report is None:
            lines.append('平台指标未生成：当前参考面无法拟合，请调整参考面或框选区域。')
        lines.extend(measurement_notes(self._result.options))
        lines.extend([f"全评价域 Sa：{stats['sa']:.6f} nm", f"全评价域 Sq：{stats['sq']:.6f} nm", f"全评价域 PV：{stats['pv']:.6f} nm", f"有效点比例：{stats['valid_ratio']:.2%}"])
        self.metrics.setPlainText("\n".join(lines))

    def shutdown(self) -> None:
        if self._analysis_thread is not None:
            self.status_label.setText('分析仍在运行，请等待完成后再关闭窗口。')
            return
        self.selection_canvas.shutdown()
        for canvas in (self.raw_surface_canvas, self.processed_surface_canvas):
            if hasattr(canvas, "shutdown"):
                canvas.shutdown()

    def closeEvent(self, event) -> None:
        if self._analysis_thread is not None:
            self.status_label.setText('分析仍在运行，请等待完成后再关闭窗口。')
            event.ignore()
            return
        self.shutdown()
        super().closeEvent(event)
