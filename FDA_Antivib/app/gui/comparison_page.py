"""独立双文件对比分析入口，管理后台加载、结果失效及轮廓联动。"""
from __future__ import annotations

from pathlib import Path
from collections.abc import Callable
from functools import partial
from typing import assert_never

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PySide6.QtCore import QSignalBlocker, QThread, Slot
from PySide6.QtWidgets import QFileDialog, QFrame, QHBoxLayout, QScrollArea, QTabWidget, QVBoxLayout, QWidget

from app.core.height_comparison import (
    ComparisonData, ComparisonError, ProfileComparison, ProfilePath, compare_profiles, load_comparison,
)
from app.gui.comparison_controls import ComparisonControls, ProfileMode
from app.core.comparison_leveling import LevelingMethod, level_comparison
from app.gui.comparison_region_dialog import select_comparison_regions
from app.core.profile_export import export_comparison_profile
from app.gui.comparison_figures import ComparisonMapCanvas, ComparisonProfileCanvas
from app.gui.comparison_surface import ComparisonSurfaceCanvas
from app.gui.comparison_worker import ComparisonWorker


def canvas_tab(canvas: FigureCanvasQTAgg) -> QWidget:
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(NavigationToolbar2QT(canvas, page))
    layout.addWidget(canvas, 1)
    return page


class ComparisonAnalysisPage(QFrame):
    def __init__(self, parent: QWidget | None = None, *, render_enabled: bool = True) -> None:
        super().__init__(parent)
        self.setObjectName('AnalysisPage')
        self.data: ComparisonData | None = None
        self.raw_data: ComparisonData | None = None
        self._pending_label = '导入原值（未调平）'
        self.path: ProfilePath | None = None
        self.profile: ProfileComparison | None = None
        self._analysis_thread: QThread | None = None
        self._worker: ComparisonWorker | None = None
        self.controls = ComparisonControls()
        self.status_label = self.controls.status_label
        self.map_canvas = ComparisonMapCanvas()
        self.surface_canvas = ComparisonSurfaceCanvas(render_enabled=render_enabled)
        self.profile_canvas = ComparisonProfileCanvas()
        self.tabs = QTabWidget()
        self.tabs.addTab(canvas_tab(self.map_canvas), '二维对比')
        self.tabs.addTab(self.surface_canvas, '三维对比')
        self.tabs.addTab(canvas_tab(self.profile_canvas), '轮廓对比')
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(340)
        scroll.setMaximumWidth(410)
        scroll.setWidget(self.controls)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(scroll)
        self.controls.inputs_changed.connect(self._invalidate)
        self.controls.profile_changed.connect(self._update_profile)
        self.controls.select_line_button.clicked.connect(self._begin_line_selection)
        self.controls.load_button.clicked.connect(self._load)
        self.controls.export_button.clicked.connect(self._export_profile)
        self.controls.leveling.apply_button.clicked.connect(self._level)
        self.controls.leveling.restore_button.clicked.connect(self._restore)
        self.map_canvas.path_selected.connect(self.controls.set_path)
        self.map_canvas.point_selected.connect(self.controls.profile_status.setText)
        self.tabs.currentChanged.connect(self._render_tab)

    def _invalidate(self) -> None:
        self.data, self.path, self.profile = None, None, None
        self.raw_data = None
        self.controls.leveling.setEnabled(False)
        self.controls.leveling.result_label.setText('当前：等待导入')
        self.controls.profile_group.setEnabled(False)
        self.controls.export_button.setEnabled(False)
        self.controls.load_button.setEnabled(self.controls.ready() and self._analysis_thread is None)
        self.status_label.setText('输入已更改，请点击“导入并对比”。高度换算系数不能为 0。')
        self.map_canvas.clear_data()
        self.surface_canvas.clear_data()
        self.profile_canvas.clear_data()

    def _load(self) -> None:
        if self._analysis_thread is not None or not self.controls.ready():
            return
        self._invalidate()
        self._pending_label = '导入原值（未调平）'
        self._start_worker(partial(load_comparison, self.controls.paths(), self.controls.conversion_factors()),
                           '正在后台读取两组高度数据…')

    def _start_worker(self, operation: Callable[[], ComparisonData], message: str) -> None:
        self.controls.load_button.setEnabled(False)
        self.controls.leveling.setEnabled(False)
        self.controls.profile_group.setEnabled(False)
        self.map_canvas.set_selecting(False)
        for group in self.controls.file_groups:
            group.setEnabled(False)
        self.status_label.setText(message)
        thread = QThread(self)
        worker = ComparisonWorker(operation)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.loaded.connect(self._loaded)
        worker.failed.connect(self.status_label.setText)
        worker.loaded.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._finalize_load)
        self._analysis_thread, self._worker = thread, worker
        thread.start()

    @Slot(ComparisonData)
    def _loaded(self, data: ComparisonData) -> None:
        first_load = self.raw_data is None
        if first_load:
            self.raw_data = data
            self.controls.configure_data(data)
        self.data = data
        self.controls.leveling.setEnabled(True)
        self.controls.leveling.result_label.setText(f'当前：{self._pending_label}')
        self.surface_canvas.clear_data()
        self.map_canvas.draw_comparison(data)
        rows, cols = data.common_shape
        self.status_label.setText(
            f'数据 A：{data.first.shape[0]} × {data.first.shape[1]}；'
            f'数据 B：{data.second.shape[0]} × {data.second.shape[1]}。\n'
            f'轮廓共同区域：{rows} 行 × {cols} 列。二维、三维使用统一高度色标。'
        )
        if first_load:
            self.tabs.setCurrentIndex(0)
        self._render_tab(self.tabs.currentIndex())
        self._update_profile()

    @Slot()
    def _finalize_load(self) -> None:
        thread = self._analysis_thread
        if thread is not None:
            # finished 发出后，工作线程仍可能处理 deferred delete；等待原生收尾
            # 完成再释放 Python 引用，避免快速重试或关窗时交叉销毁 QObject。
            thread.wait()
        for group in self.controls.file_groups:
            group.setEnabled(True)
        self.controls.load_button.setEnabled(self.controls.ready())
        self.controls.leveling.setEnabled(self.data is not None)
        self.controls.profile_group.setEnabled(self.data is not None)
        self._analysis_thread, self._worker = None, None
        if thread is not None:
            thread.deleteLater()

    def _level(self) -> None:
        source = self.raw_data
        if source is None or self._analysis_thread is not None:
            return
        method = self.controls.leveling.selected_method()
        regions = None
        if method is LevelingMethod.THREE_REGIONS:
            regions = select_comparison_regions(source, self)
            if regions is None:
                return
        self._pending_label = method.value
        self._start_worker(partial(level_comparison, source, method, regions), f'正在后台进行{method.value}…')

    def _restore(self) -> None:
        if self.raw_data is not None and self._analysis_thread is None:
            self._pending_label = '导入原值（未调平）'
            self._loaded(self.raw_data)

    def _update_profile(self) -> None:
        data = self.data
        if data is None:
            return
        self.map_canvas.set_selecting(False)
        rows, cols = data.common_shape
        mode = ProfileMode(self.controls.profile_mode.currentIndex())
        is_line = mode is ProfileMode.LINE
        self.controls.profile_index.setEnabled(not is_line)
        for spin in self.controls.endpoints:
            spin.setEnabled(is_line)
        with QSignalBlocker(self.controls.profile_index):
            self.controls.profile_index.setMaximum(cols if mode is ProfileMode.COLUMN else rows)
        index = self.controls.profile_index.value() - 1
        match mode:
            case ProfileMode.ROW:
                path = ProfilePath((0, index), (cols - 1, index))
            case ProfileMode.COLUMN:
                path = ProfilePath((index, 0), (index, rows - 1))
            case ProfileMode.LINE:
                x1, y1, x2, y2 = (spin.value() - 1 for spin in self.controls.endpoints)
                path = ProfilePath((x1, y1), (x2, y2))
            case unreachable:
                assert_never(unreachable)
        self.path = path
        self.controls.export_button.setEnabled(False)
        self.map_canvas.draw_path(path)
        try:
            self.profile = compare_profiles(data, path)
        except ComparisonError as error:
            self.profile = None
            self.controls.profile_status.setText(str(error))
            self.profile_canvas.show_message(str(error))
            return
        self.profile_canvas.draw_profile(self.profile, path, data.names)
        self.controls.export_button.setEnabled(True)
        if self.profile.valid_count:
            self.controls.profile_status.setText(
                f'共同有效点：{self.profile.valid_count}；'
                f'平均差 B−A：{self.profile.mean_delta:.4g} nm；'
                f'差值 RMS：{self.profile.rmse:.4g} nm。\n'
                '端点从 1 开始；蓝色实线为 A，红色实线为 B。'
            )
        else:
            self.controls.profile_status.setText('此轮廓没有共同有效点；请调整行列或端点。无效点保留为断线。')

    def _begin_line_selection(self) -> None:
        if self.data is None:
            return
        self.controls.profile_mode.setCurrentIndex(ProfileMode.LINE)
        self.tabs.setCurrentIndex(0)
        self.map_canvas.set_selecting(True)
        self.controls.export_button.setEnabled(False)
        self.controls.profile_status.setText('请在任一二维图的共同区域内依次点击起点和终点。')

    def _render_tab(self, index: int) -> None:
        if index == 1 and self.data is not None and not self.surface_canvas.is_prepared:
            self.surface_canvas.draw_comparison(self.data)

    def _export_profile(self) -> None:
        if self.profile is None:
            return
        suggested = self.controls.paths()[0].parent / '轮廓对比.txt'
        filename, selected_filter = QFileDialog.getSaveFileName(
            self, '导出轮廓数据供 Origin 绘图', str(suggested),
            'Tab-separated Text (*.txt);;CSV Files (*.csv)',
        )
        if not filename:
            return
        target = Path(filename)
        if not target.suffix:
            target = target.with_suffix('.csv' if selected_filter.startswith('CSV') else '.txt')
        try:
            export_comparison_profile(target, self.profile, self.path)
        except (OSError, ValueError) as error:
            self.controls.profile_status.setText(f'导出失败：{error}')
        else:
            self.controls.profile_status.setText(f'已导出当前两组轮廓：{target}\n列为图中像素坐标、A(nm)、B(nm)、B−A(nm)；无效高度留空。')

    def shutdown(self) -> None:
        if self._analysis_thread is not None:
            self.status_label.setText('数据仍在处理，请等待完成后再关闭窗口。')
            return
        self.map_canvas.shutdown()
        self.surface_canvas.shutdown()

    def closeEvent(self, event) -> None:
        if self._analysis_thread is not None:
            self.status_label.setText('数据仍在处理，请等待完成后再关闭窗口。')
            event.ignore()
            return
        self.shutdown()
        super().closeEvent(event)
