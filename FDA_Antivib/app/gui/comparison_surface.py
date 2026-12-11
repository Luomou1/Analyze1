"""两组表面共用高度范围、像素比例和相机的三维预览。"""
from __future__ import annotations

from typing import Final, TypeAlias

from pyvistaqt import QtInteractor
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QLabel, QStackedLayout, QVBoxLayout, QWidget

from app.core.height_comparison import ComparisonData
from app.plotting.surface_jobs import PreparedSurface, SurfaceJobs, prepare_surface
from app.plotting.surface_style import (
    SURFACE_CMAP, SurfaceDisplayControls, compact_scalar_bar, configure_surface_scene,
)

PreparedPair: TypeAlias = tuple[PreparedSurface, PreparedSurface]
CAMERA_FRAME_RATIO: Final = 0.85


def prepare_comparison_surfaces(data: ComparisonData) -> PreparedPair:
    """网格保持共同像素比例，尺寸不同的表面不拉伸到相同面积。"""
    rows = max(data.first.shape[0], data.second.shape[0])
    cols = max(data.first.shape[1], data.second.shape[1])
    surfaces: list[PreparedSurface] = []
    for matrix in (data.first, data.second):
        prepared = prepare_surface(matrix, data.height_limits)
        prepared.mesh.scale(((matrix.shape[1] - 1) / (cols - 1),
                             (matrix.shape[0] - 1) / (rows - 1), 1.0), inplace=True)
        surfaces.append(prepared)
    return surfaces[0], surfaces[1]


class ComparisonSurfaceCanvas(QWidget):
    def __init__(self, *, render_enabled: bool = True) -> None:
        super().__init__()
        self._render_enabled = render_enabled
        self.plotter: QtInteractor | None = None
        self.is_prepared = False
        self._closed = False
        self._shape = (2, 2)
        self._data: ComparisonData | None = None
        self.controls = SurfaceDisplayControls(self._apply_display, self.reset_view)
        self._message = QLabel('导入两组数据后点击此标签页查看三维图。')
        self._message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._message.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.controls)
        self._stack = QStackedLayout()
        self._stack.addWidget(self._message)
        layout.addLayout(self._stack, 1)
        self._jobs = SurfaceJobs(self, self._failed)

    def clear_data(self) -> None:
        self._jobs.cancel()
        self._data = None
        self.is_prepared = False
        if self.plotter is not None:
            self.plotter.clear()
        self._message.setText('导入两组数据后点击此标签页查看三维图。')
        self._stack.setCurrentWidget(self._message)

    def draw_comparison(self, data: ComparisonData) -> None:
        if self._closed:
            return
        self._data = data
        self._shape = (max(data.first.shape[0], data.second.shape[0]),
                       max(data.first.shape[1], data.second.shape[1]))
        self._message.setText('正在准备两组全分辨率三维表面…')
        self._stack.setCurrentWidget(self._message)
        self.is_prepared = True
        if self._render_enabled:
            self._jobs.submit(lambda: prepare_comparison_surfaces(data), self._draw_prepared)
        else:
            self._draw_prepared(prepare_comparison_surfaces(data))

    def _failed(self, message: str) -> None:
        self.is_prepared = False
        self._message.setText(message + '\n切换标签页可重试。')
        self._stack.setCurrentWidget(self._message)

    def _draw_prepared(self, surfaces: PreparedPair) -> None:
        data = self._data
        if self._closed or data is None:
            return
        if not self._render_enabled:
            self._message.setText('两组三维网格已准备，使用共同高度色标与像素比例。')
            return
        if self.plotter is None:
            self.plotter = QtInteractor(self, shape=(1, 2), auto_update=False, multi_samples=0)
            self._stack.addWidget(self.plotter)
        plotter = self.plotter
        plotter.suppress_rendering = True
        try:
            plotter.clear()
            for index, prepared in enumerate(surfaces):
                plotter.subplot(0, index)
                configure_surface_scene(plotter)
                if prepared.mesh.n_cells:
                    plotter.add_mesh(prepared.mesh, scalars='height', cmap=SURFACE_CMAP,
                                     clim=data.height_limits, smooth_shading=True,
                                     scalar_bar_args={**compact_scalar_bar(), 'title': f'{chr(65 + index)} (nm)'})
                else:
                    plotter.add_text('No connected valid pixels', position='lower_edge', font_size=10, color='#e2e8f0')
                plotter.add_text(f'{chr(65 + index)}: {data.names[index]}', position='upper_edge',
                                 font_size=10, color='#e2e8f0')
                plotter.show_bounds(bounds=(0, 1, 0, 1, 0, 1),
                                    axes_ranges=(1, self._shape[1], 1, self._shape[0], *data.height_limits),
                                    xtitle='X (pixels)', ytitle='Y (pixels)', ztitle='Height (nm)',
                                    grid='back', location='outer', color='#cbd5e1', font_size=10)
                self.controls.apply(plotter, self._shape)
            plotter.link_views()
            self.reset_view()
        finally:
            plotter.suppress_rendering = False
        self._stack.setCurrentWidget(plotter)
        self._render()
        # Qt 完成布局后才能取得每个视口的实际宽高比，再按该尺寸统一取景。
        QTimer.singleShot(0, self.reset_view)

    def _apply_display(self) -> None:
        if self.plotter is None or self._closed:
            return
        for index in range(2):
            self.plotter.subplot(0, index)
            self.controls.apply(self.plotter, self._shape)
        self._render()

    def reset_view(self) -> None:
        if self.plotter is not None and not self._closed:
            self.plotter.view_isometric(render=False)
            # 每个子视口比完整窗口更窄；按屏幕投影取景，给坐标刻度保留边距。
            self.plotter.renderer.ResetCameraScreenSpace(CAMERA_FRAME_RATIO)
            # view_isometric 默认将 camera_set 置回 False；首次截图/渲染会再次
            # 自动重置相机，覆盖双视口的取景。显式确认后保持两幅图的完整边界。
            self.plotter.camera_set = True
            self._render()

    def _render(self) -> None:
        if self.plotter is not None and not self._closed and self.isVisible():
            self.plotter.render()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._render()

    def shutdown(self) -> None:
        self._jobs.cancel()
        if self._closed:
            return
        self._closed = True
        if self.plotter is not None:
            self.plotter.close()

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)
