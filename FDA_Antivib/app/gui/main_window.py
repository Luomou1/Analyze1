from __future__ import annotations
"""主窗口模块。

该文件负责把参数面板、结果图层、后台线程 worker 和导出功能整合到一个
统一的桌面界面中，是 GUI 端的主要控制器。
"""

from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QEvent, QProcess, QProcessEnvironment, Qt, QThread, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QAbstractSpinBox,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QPlainTextEdit,
    QSizePolicy,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app import APP_NAME, __version__
from app.reconstruction.diagnostics import build_pixel_analysis
from app.reconstruction.antivib_config import ANTIVIB_MODES, DEFAULT_SPATIAL_STRIDE
from app.reconstruction.bridge_config import BRIDGE_MODES, CENTROID
from app.gui.gfda_controls import GfdaControls
from app.gui.gfda_1_controls import Gfda1Controls
from app.gui.fda_controls import FdaControls
from app.gui.high2g_controls import High2GNewControls
from app.gui.metro_controls import MetroControls
from app.core.result_model import AnalysisResult
from app.gui.theme import ThemeMode, build_stylesheet, resolve_theme_mode
from app.gui.widgets import SectionHeader, StepButton
from app.pipeline.io import collect_image_files
from app.pipeline.scan_log import load_actual_positions_um
from app.pipeline.session import AnalysisParams, AnalysisSession
from app.update_checker import UpdateInfo

if TYPE_CHECKING:
    from app.gui.worker import AnalysisWorker, GlobalK0Worker
    from app.gui.fringe_profile_window import FringeProfileWindow
    from app.gui.pixel_window import PixelAnalysisWindow
    from app.gui.scan_trajectory import ScanTrajectoryTab
    from app.gui.height_intensity import HeightIntensityTab
    from app.plotting.preview import HeatmapCanvas

TAU = 2.0 * np.pi

DEFAULT_FIXED_K0_VALUE = 11.15


def SurfaceCanvas():
    """首次使用时再导入绘图模块，保留原有的画布构造入口。"""
    from app.plotting.preview import SurfaceCanvas as Canvas
    return Canvas()


def ComparisonCanvas():
    from app.plotting.preview import ComparisonCanvas as Canvas
    return Canvas()


class ExportSelectionDialog(QDialog):
    """导出选择对话框，允许用户勾选要导出的键。"""

    def __init__(self, title: str, options: list[tuple[str, str]], parent=None) -> None:
        """根据给定选项动态生成多选框。"""
        super().__init__(parent)
        self.setWindowTitle(title)
        self._checkboxes: dict[str, QCheckBox] = {}

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("请选择要导出的内容："))

        for key, label in options:
            checkbox = QCheckBox(label)
            checkbox.setChecked(False)
            self._checkboxes[key] = checkbox
            layout.addWidget(checkbox)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_keys(self) -> list[str]:
        """返回当前被勾选的导出键。"""
        return [key for key, checkbox in self._checkboxes.items() if checkbox.isChecked()]


class AutoK0Dialog(QDialog):
    """自动估计 K0 参数配置对话框。"""

    def __init__(self, parent=None) -> None:
        """初始化候选像素比例控件。"""
        super().__init__(parent)
        self.setWindowTitle("自动定 K0")

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.candidate_ratio = QDoubleSpinBox()
        self.candidate_ratio.setDecimals(1)
        self.candidate_ratio.setRange(0.1, 100.0)
        self.candidate_ratio.setValue(10.0)
        self.candidate_ratio.setSuffix("%")
        form.addRow("候选像素比例", self.candidate_ratio)

        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> dict[str, float | int | str]:
        """导出当前对话框配置值，供 worker 启动时使用。"""
        return {
            "candidate_ratio": float(self.candidate_ratio.value()) / 100.0,
        }


def _populate_zero_padding_combo(combo: QComboBox, frame_count: int | None = None) -> None:
    """填充统一补零选项；固定长度选项不随有效帧数改名，避免用户选择跳变。"""
    current_data = combo.currentData()
    combo.blockSignals(True)
    combo.clear()
    combo.addItem("1x", "none")
    combo.addItem("256", "fixed_256")
    combo.addItem("512", "fixed_512")
    combo.addItem("1024", "fixed_1024")
    combo.addItem("2x", "factor_2")
    combo.addItem("4x", "factor_4")
    combo.addItem("8x", "factor_8")
    if current_data is not None:
        index = combo.findData(current_data)
        if index >= 0:
            combo.setCurrentIndex(index)
    elif combo.findData("fixed_512") >= 0:
        combo.setCurrentIndex(combo.findData("fixed_512"))
    combo.blockSignals(False)


class MainWindow(QMainWindow):
    """应用主窗口：参数输入、分析调度、可视化与导出统一入口。"""

    def __init__(self) -> None:
        """初始化状态字段并构建整套界面。"""
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self._thread: QThread | None = None
        self._update_thread: QThread | None = None
        self._update_worker: object | None = None
        self._worker: AnalysisWorker | None = None
        self._k0_worker: GlobalK0Worker | None = None
        self._result: AnalysisResult | None = None
        self._auto_k0_result: dict | None = None
        self._analysis_cube = None
        self._analysis_full_cube = None
        self._analysis_params: AnalysisParams | None = None
        self._pixel_window: PixelAnalysisWindow | None = None
        self._fringe_profile_window: FringeProfileWindow | None = None
        self._plot_info_labels: dict[str, QLabel] = {}
        self._plot_tabs: dict[str, QWidget] = {}
        self._diagnostic_tab: QWidget | None = None
        self._scan_trajectory_tab: ScanTrajectoryTab | None = None
        self._bridge_diagnostics_tab = None
        self._origin_exporting = None
        self._height_intensity_tab: HeightIntensityTab | None = None
        self._diagnostic_summary: QPlainTextEdit | None = None
        self._theme_mode: ThemeMode = "light"
        self._result_host_layout: QVBoxLayout | None = None
        self._algorithm_config_touched = False
        self.setMinimumSize(1180, 760)
        self._build_ui()
        self._install_wheel_guards()
        self._apply_theme()
        style_hints = QGuiApplication.styleHints()
        if hasattr(style_hints, "colorSchemeChanged"):
            style_hints.colorSchemeChanged.connect(self._handle_system_color_scheme_changed)

    def _build_ui(self) -> None:
        """构建工业分析控制台根布局。"""
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        self.setCentralWidget(root)

        self.main_pages = QStackedWidget()
        self.main_pages.addWidget(self._build_workbench_page())
        # 预留原有导航位置。未访问分析页时不加载其频谱、三维和绘图依赖。
        for _ in self._analysis_pages:
            self.main_pages.addWidget(QWidget())
        self.main_pages.addWidget(self._build_settings_page())
        root_layout.addWidget(self._build_top_command_bar(), 0)

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(8, 8, 8, 8)
        body_layout.setSpacing(8)
        body_layout.addWidget(self.main_pages, 1)
        root_layout.addWidget(body, 1)
        root_layout.addWidget(self._build_bottom_panel(), 0)

        self._select_main_page(0)
        self._select_step(0)

    def _build_top_command_bar(self) -> QWidget:
        """构建扁平顶部栏：只保留品牌和一级页面切换。"""
        bar = QFrame()
        bar.setObjectName("TopCommandBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 4, 16, 4)
        layout.setSpacing(8)

        brand = QLabel(APP_NAME)
        brand.setObjectName("BrandText")
        layout.addWidget(brand, 0)

        self.global_nav_group = QButtonGroup(self)
        self.global_nav_group.setExclusive(True)
        self.global_nav_buttons: list[QPushButton] = []
        for index, title in enumerate(("工作台", "平面分析", "台阶分析", "对比分析", "设置")):
            button = QPushButton(title)
            button.setObjectName("TopNavButton")
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, page=index: self._select_main_page(page))
            self.global_nav_group.addButton(button, index)
            self.global_nav_buttons.append(button)
            layout.addWidget(button, 0)

        layout.addStretch(1)
        self.update_button = QPushButton("检查更新")
        self.update_button.setObjectName("TopNavButton")
        self.update_button.setToolTip(f"当前版本 {__version__}，检查 GitHub Releases 中的新版本。")
        self.update_button.clicked.connect(self._check_for_updates)
        layout.addWidget(self.update_button, 0)
        return bar

    def _build_workbench_page(self) -> QWidget:
        """构建步骤导航、结果画布和当前参数三栏工作台。"""
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.step_rail = self._build_step_rail()
        parameter_panel = self._build_parameter_panel()
        self.result_workspace = self._build_center_panel()

        self.workbench_result_host = QWidget()
        self.workbench_result_host.setMinimumSize(0, 0)
        self.workbench_result_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.workbench_result_layout = QVBoxLayout(self.workbench_result_host)
        self.workbench_result_layout.setContentsMargins(0, 0, 0, 0)
        self.workbench_result_layout.setSpacing(0)
        self.workbench_result_layout.addWidget(self.result_workspace)
        self._result_host_layout = self.workbench_result_layout

        layout.addWidget(self.step_rail, 0)
        layout.addWidget(self.workbench_result_host, 1)
        layout.addWidget(parameter_panel, 0)
        return page


    def _build_settings_page(self) -> QWidget:
        """构建主题与全局显示设置页面。"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        title = QLabel("界面设置")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        card = QFrame()
        card.setObjectName("SettingsCard")
        card.setMaximumWidth(540)
        card_layout = QFormLayout(card)
        card_layout.setContentsMargins(16, 16, 16, 16)
        card_layout.setSpacing(8)
        self.theme_combo = QComboBox()
        self.theme_combo.addItem("跟随系统", "system")
        self.theme_combo.addItem("浅色", "light")
        self.theme_combo.addItem("深色", "dark")
        self.theme_combo.setCurrentIndex(self.theme_combo.findData("light"))
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        card_layout.addRow("主题模式", self.theme_combo)
        layout.addWidget(card, 0)
        layout.addStretch(1)
        return page

    def _build_step_rail(self) -> QWidget:
        """构建三步分析流程导航。"""
        rail = QFrame()
        rail.setObjectName("StepRail")
        rail.setMinimumWidth(220)
        rail.setMaximumWidth(240)
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("分析流程")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)
        self.step_button_group = QButtonGroup(self)
        self.step_button_group.setExclusive(True)
        self.step_buttons: list[StepButton] = []
        for index, (number, label) in enumerate(
            (
                ("01", "数据与扫描"),
                ("02", "算法与运行"),
            )
        ):
            button = StepButton(number, label)
            button.clicked.connect(lambda checked=False, step=index: self._select_step(step))
            self.step_button_group.addButton(button, index)
            self.step_buttons.append(button)
            layout.addWidget(button)

        layout.addSpacing(8)
        self.active_range_summary = QWidget()
        range_layout = QVBoxLayout(self.active_range_summary)
        range_layout.setContentsMargins(0, 0, 0, 0)
        range_title = QLabel("有效范围")
        range_title.setObjectName("SectionTitle")
        range_layout.addWidget(range_title)
        range_grid = QGridLayout()
        range_grid.setContentsMargins(0, 0, 0, 0)
        range_grid.setHorizontalSpacing(8)
        range_grid.setVerticalSpacing(4)
        range_grid.addWidget(QLabel("帧范围"), 0, 0)
        self.active_range_label = QLabel("未确认")
        range_grid.addWidget(self.active_range_label, 0, 1)
        range_grid.addWidget(QLabel("帧数"), 1, 0)
        self.active_frame_count_label = QLabel("-")
        range_grid.addWidget(self.active_frame_count_label, 1, 1)
        range_layout.addLayout(range_grid)
        layout.addWidget(self.active_range_summary)

        self.k0_summary = QWidget()
        k0_layout = QVBoxLayout(self.k0_summary)
        k0_layout.setContentsMargins(0, 0, 0, 0)
        k0_layout.setSpacing(4)
        k0_title = QLabel("公共 K0")
        k0_title.setObjectName("SectionTitle")
        k0_layout.addWidget(k0_title)
        k0_grid = QGridLayout()
        k0_grid.setContentsMargins(0, 0, 0, 0)
        k0_grid.setHorizontalSpacing(8)
        k0_grid.setVerticalSpacing(4)
        self.auto_k0_value_label = QLabel("-")
        self.auto_k0_prominence_label = QLabel("-")
        self.auto_k0_window_label = QLabel("-")
        self.auto_k0_pad_label = QLabel("-")
        self.auto_k0_candidates_label = QLabel("-")
        for row, (label, value) in enumerate(
            (
                ("K0", self.auto_k0_value_label),
                ("背景幅值", self.auto_k0_prominence_label),
                ("窗函数", self.auto_k0_window_label),
                ("补零", self.auto_k0_pad_label),
                ("有效像素数", self.auto_k0_candidates_label),
            )
        ):
            k0_grid.addWidget(QLabel(label), row, 0)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            k0_grid.addWidget(value, row, 1)
        k0_layout.addLayout(k0_grid)
        layout.addWidget(self.k0_summary)

        self.readout_group = QWidget()
        readout_layout = QVBoxLayout(self.readout_group)
        readout_layout.setContentsMargins(0, 0, 0, 0)
        readout_layout.setSpacing(4)
        readout_title = QLabel("当前读数")
        readout_title.setObjectName("SectionTitle")
        readout_layout.addWidget(readout_title)
        readout_grid = QGridLayout()
        readout_grid.setContentsMargins(0, 0, 0, 0)
        readout_grid.setHorizontalSpacing(8)
        readout_grid.setVerticalSpacing(4)
        self.layer_label = QLabel("-")
        self.x_label = QLabel("-")
        self.y_label = QLabel("-")
        self.value_label = QLabel("-")
        for row, (label, value) in enumerate(
            (
                ("图层", self.layer_label),
                ("X", self.x_label),
                ("Y", self.y_label),
                ("值", self.value_label),
            )
        ):
            readout_grid.addWidget(QLabel(label), row, 0)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            readout_grid.addWidget(value, row, 1)
        readout_layout.addLayout(readout_grid)
        layout.addWidget(self.readout_group)
        self.readout_group.hide()
        self.readout_label: QLabel | None = None

        self.export_text_button = QPushButton("导出数据")
        self.export_text_button.setObjectName("ExportButton")
        self.export_text_button.clicked.connect(self._export_text)
        self.export_text_button.setEnabled(False)
        self.export_figures_button = QPushButton("导出图片")
        self.export_figures_button.setObjectName("ExportButton")
        self.export_figures_button.clicked.connect(self._export_figures)
        self.export_figures_button.setEnabled(False)
        export_row = QHBoxLayout()
        export_row.setContentsMargins(0, 0, 0, 0)
        export_row.setSpacing(6)
        export_row.addWidget(self.export_text_button)
        export_row.addWidget(self.export_figures_button)
        layout.addLayout(export_row)
        layout.addStretch(1)

        log_title = QLabel("运行日志")
        log_title.setObjectName("SectionTitle")
        layout.addWidget(log_title)
        self.rail_log = QPlainTextEdit()
        self.rail_log.setObjectName("RailLog")
        self.rail_log.setFrameShape(QFrame.NoFrame)
        self.rail_log.setReadOnly(True)
        self.rail_log.setMaximumBlockCount(120)
        self.rail_log.setFixedHeight(112)
        self.rail_log.setPlaceholderText("等待任务")
        layout.addWidget(self.rail_log, 0)
        self.log = self.rail_log
        return rail

    def _build_parameter_panel(self) -> QWidget:
        """构建只显示当前步骤的参数面板。"""
        panel = QFrame()
        panel.setObjectName("ParameterPanel")
        panel.setMinimumWidth(312)
        panel.setMaximumWidth(360)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self.parameter_title = QLabel("数据与扫描")
        self.parameter_title.setObjectName("PageTitle")
        layout.addWidget(self.parameter_title)

        self.parameter_stack = QStackedWidget()
        self.parameter_stack.addWidget(self._build_data_parameter_page())
        self.parameter_stack.addWidget(self._build_algorithm_parameter_page())
        layout.addWidget(self.parameter_stack, 1)

        self.folder_edit.textChanged.connect(self._refresh_step_states)
        self.mat_edit.textChanged.connect(self._refresh_step_states)
        self.fixed_k0.valueChanged.connect(self._refresh_step_states)
        self.scan_log_edit.textChanged.connect(self._refresh_step_states)
        self._update_data_source_ui()
        self._update_sampling_mode_ui()
        self._refresh_step_states()
        return panel

    def _wrap_parameter_content(self, content: QWidget) -> QWidget:
        """当前参数页使用固定布局，不创建滚动容器。"""
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        return content

    def _install_wheel_guards(self, root: QWidget | None = None) -> None:
        """禁止滚轮修改下拉框和数值框，避免浏览页面时误改参数。"""
        root = self if root is None else root
        guarded_widgets = [
            *root.findChildren(QComboBox),
            *root.findChildren(QAbstractSpinBox),
            *root.findChildren(QPlainTextEdit),
        ]
        for widget in guarded_widgets:
            widget.setProperty("wheelGuard", True)
            widget.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        """拦截受保护参数控件的滚轮事件。"""
        if event.type() == QEvent.Type.Wheel and watched.property("wheelGuard"):
            event.ignore()
            return True
        return super().eventFilter(watched, event)

    def _build_data_parameter_page(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(8)
        layout.addWidget(SectionHeader("输入数据"))

        form = QFormLayout()
        form.setSpacing(8)
        self.data_source = QComboBox()
        self.data_source.addItem("图像文件夹", "image_folder")
        self.data_source.addItem("MAT 数据", "mat_file")
        self.data_source.currentIndexChanged.connect(self._update_data_source_ui)
        form.addRow("来源", self.data_source)

        self.image_intensity_mode = QComboBox()
        self.image_intensity_mode.addItem("8-bit 灰度兼容", "legacy_8bit")
        self.image_intensity_mode.addItem("Mono12（16 位左对齐）", "mono12_uint16")
        mono12_index = self.image_intensity_mode.findData("mono12_uint16")
        if mono12_index >= 0:
            self.image_intensity_mode.setCurrentIndex(mono12_index)
        self.image_intensity_mode.currentIndexChanged.connect(self._refresh_step_states)
        form.addRow("图像灰度", self.image_intensity_mode)

        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("选择单轮图像目录")
        self.folder_button = QPushButton("选择")
        self.folder_button.clicked.connect(self._choose_folder)
        form.addRow("图像目录", self._build_file_row(self.folder_edit, self.folder_button))

        self.mat_edit = QLineEdit()
        self.mat_edit.setPlaceholderText("选择含三维强度矩阵的 MAT 文件")
        self.mat_button = QPushButton("选择")
        self.mat_button.clicked.connect(self._choose_mat_file)
        form.addRow("MAT 文件", self._build_file_row(self.mat_edit, self.mat_button))
        layout.addLayout(form)

        layout.addWidget(SectionHeader("扫描参数"))
        sampling_form = QFormLayout()
        sampling_form.setSpacing(8)
        self.start_height = QDoubleSpinBox()
        self.start_height.setDecimals(4)
        self.start_height.setRange(-1e6, 1e6)
        sampling_form.addRow("起始高度（μm）", self.start_height)

        self.sampling_mode = QComboBox()
        self.sampling_mode.addItem("均匀采样", "uniform")
        self.sampling_mode.addItem("非均匀采样", "nonuniform")
        self.sampling_mode.currentIndexChanged.connect(self._update_sampling_mode_ui)
        sampling_form.addRow("采样模式", self.sampling_mode)

        self.step_size = QDoubleSpinBox()
        self.step_size.setDecimals(6)
        self.step_size.setRange(0.000001, 1e6)
        self.step_size.setValue(0.05)
        self.step_size_label = QLabel("步长（μm）")
        sampling_form.addRow(self.step_size_label, self.step_size)

        self.scan_log_edit = QLineEdit()
        self.scan_log_button = QPushButton("选择")
        self.scan_log_button.clicked.connect(self._choose_scan_log)
        self.scan_log_edit.textChanged.connect(self._refresh_scan_log_summary)
        sampling_form.addRow("scan_log", self._build_file_row(self.scan_log_edit, self.scan_log_button))

        self.scan_log_summary_label = QLabel("未加载 scan_log")
        self.scan_log_summary_label.setObjectName("MutedLabel")
        self.scan_log_summary_label.setWordWrap(True)
        sampling_form.addRow("位移摘要", self.scan_log_summary_label)
        layout.addLayout(sampling_form)
        layout.addStretch(1)
        return self._wrap_parameter_content(content)


    def _build_algorithm_parameter_page(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(8)
        layout.addWidget(SectionHeader("重建参数"))

        form = QFormLayout()
        self._algorithm_form = form
        form.setSpacing(8)
        self.fixed_k0 = QDoubleSpinBox()
        self.fixed_k0.setDecimals(6)
        self.fixed_k0.setRange(0.0, 1e6)
        self.fixed_k0.setEnabled(True)
        self.fixed_k0.setSpecialValueText("自动计算")
        self.fixed_k0.setKeyboardTracking(False)
        self.fixed_k0.setToolTip("High1G / High 2G / GFDA 使用手动公共K0；GFDA 同时用它建立扫描尺度，设为0恢复自动。")
        self.fixed_k0.setValue(0.0)
        self._manual_common_k0 = False
        self._bridge_k0_mode = None
        self._manual_k0_values = {}
        self.fixed_k0.valueChanged.connect(self._mark_common_k0_manual)
        form.addRow("公共 K0（rad/μm）", self.fixed_k0)

        self.window_size = QSpinBox()
        self.window_size.setRange(1, 200)
        self.window_size.setValue(3)
        form.addRow("左右各取频点数", self.window_size)

        self.analysis_window_name = QComboBox()
        self.analysis_window_name.addItem("None", "none")
        none_window_index = self.analysis_window_name.findData("none")
        if none_window_index >= 0:
            self.analysis_window_name.setCurrentIndex(none_window_index)
        form.addRow("窗函数", self.analysis_window_name)

        self.analysis_zero_padding_mode = QComboBox()
        _populate_zero_padding_combo(self.analysis_zero_padding_mode)
        form.addRow("补零", self.analysis_zero_padding_mode)

        self.expand_active_range_checkbox = QCheckBox("扩大有效范围")
        form.addRow("范围扩展", self.expand_active_range_checkbox)
        self.active_range_left_expansion_frames = QSpinBox()
        self.active_range_left_expansion_frames.setRange(0, 10000)
        self.active_range_left_expansion_frames.setValue(35)
        self.active_range_left_expansion_frames.setEnabled(False)
        self.expand_active_range_checkbox.toggled.connect(
            self.active_range_left_expansion_frames.setEnabled
        )
        form.addRow("左扩展帧", self.active_range_left_expansion_frames)
        self.active_range_right_expansion_frames = QSpinBox()
        self.active_range_right_expansion_frames.setRange(0, 10000)
        self.active_range_right_expansion_frames.setValue(35)
        self.active_range_right_expansion_frames.setEnabled(False)
        self.expand_active_range_checkbox.toggled.connect(
            self.active_range_right_expansion_frames.setEnabled
        )
        form.addRow("右扩展帧", self.active_range_right_expansion_frames)

        self.fitting = QComboBox()
        self.fitting.addItem("加权拟合", "weighted")
        form.addRow("拟合", self.fitting)

        self.unwrap = QComboBox()
        self.unwrap.addItem("EXE连续频段展开", "exe")
        self.unwrap.addItem("unwrap1", "unwrap1")
        self.unwrap.setCurrentIndex(self.unwrap.findData("exe"))
        form.addRow("解包裹", self.unwrap)

        self.analysis_method = QComboBox()
        self.analysis_method.addItem("Normal", "normal")
        self.analysis_method.addItem("High", "high")
        self.analysis_method.addItem("High1G", "high1g")
        self.analysis_method.addItem("High 2G", "high2g")
        self.analysis_method.addItem("high2g-new", "high2g-new")
        self.analysis_method.addItem("High2G-64", "high2g-64")
        self.analysis_method.addItem("GFDA", "gfda")
        self.analysis_method.addItem("gfda_1", "gfda_1")
        self.analysis_method.addItem("LG", "lg")
        self.analysis_method.addItem("LG-JPR v0.2", "lg_jpr_v02")
        self.analysis_method.addItem("SF-V4", "sfv4")
        for mode, label in BRIDGE_MODES.items():
            self.analysis_method.addItem(label, mode)
        for mode, label in ANTIVIB_MODES.items():
            self.analysis_method.addItem(label, mode)
        self.analysis_method.addItem("GFDA-Metro", "gfda-metro")
        self.analysis_method.addItem("ModelFit", "modelfit")
        self.analysis_method.addItem("originmodelfit", "originmodelfit")
        self.analysis_method.addItem("普通FDA", "fda")
        self.analysis_method.currentIndexChanged.connect(self._update_analysis_mode_ui)
        self.analysis_method.currentIndexChanged.connect(self._mark_algorithm_configured)
        form.insertRow(0, "重建算法", self.analysis_method)
        self.analysis_mode_label = QLabel("Normal")
        self.analysis_mode_label.setObjectName("MutedLabel")
        layout.addLayout(form)
        self.gfda_controls = GfdaControls(self)
        self.gfda_controls.changed.connect(self._invalidate_gfda_preview)
        self.gfda_controls.setVisible(False)
        layout.addWidget(self.gfda_controls)
        self.fda_controls = FdaControls(self)
        self.fda_controls.changed.connect(self._invalidate_fda_preview)
        layout.addWidget(self.fda_controls)

        self._add_high2g_controls(layout)

        layout.addWidget(SectionHeader("运行"))
        self.auto_k0_button = QPushButton("自动定 K0")
        self.auto_k0_button.setObjectName("SecondaryButton")
        self.auto_k0_button.clicked.connect(self._start_auto_k0)
        self.start_button = QPushButton("开始分析")
        self.start_button.setObjectName("PrimaryButton")
        self.start_button.clicked.connect(self._start_analysis)

        run_row = QHBoxLayout()
        run_row.setSpacing(8)
        run_row.addWidget(self.auto_k0_button)
        run_row.addWidget(self.start_button)
        layout.addLayout(run_row)
        self.run_hint_label = QLabel("完成数据与扫描、算法配置后启用运行。")
        self.run_hint_label.setObjectName("MutedLabel")
        self.run_hint_label.setWordWrap(True)
        layout.addWidget(self.run_hint_label)
        layout.addStretch(1)
        return self._wrap_parameter_content(content)


    def _select_step(self, index: int) -> None:
        """切换当前参数步骤并保持控件实例和值不变。"""
        index = max(0, min(index, self.parameter_stack.count() - 1))
        titles = ("数据与扫描", "算法与运行")
        if index == 1:
            self._algorithm_config_touched = True
        self.parameter_stack.setCurrentIndex(index)
        self.parameter_title.setText(titles[index])
        self.step_buttons[index].setChecked(True)
        self._refresh_step_states()


    def _refresh_step_states(self, *_args) -> None:
        """根据当前输入给步骤导航提供轻量完成提示。"""
        data_scan_ready = self._is_data_scan_ready()
        states = (
            "complete" if data_scan_ready else "idle",
            "complete" if self._is_algorithm_ready() else "idle",
        )
        for button, state in zip(self.step_buttons, states):
            button.set_step_state(state)
        self._update_run_controls()

    def _mark_algorithm_configured(self, *_args) -> None:
        """记录用户已经进入或调整算法配置，作为运行前置条件之一。"""
        self._algorithm_config_touched = True
        self._refresh_step_states()

    def _has_selected_source(self) -> bool:
        """判断当前数据来源是否已有路径输入。"""
        if not hasattr(self, "data_source"):
            return False
        data_source = str(self.data_source.currentData())
        if data_source == "mat_file":
            return bool(self.mat_edit.text().strip())
        return bool(self.folder_edit.text().strip())

    def _requires_scan_log(self) -> bool:
        """只有显式非均匀采样模式需要 scan_log。"""
        if not hasattr(self, "sampling_mode") or not hasattr(self, "analysis_method"):
            return False
        return str(self.sampling_mode.currentData()) == "nonuniform"

    def _is_data_scan_ready(self) -> bool:
        """数据路径和采样前置条件均满足时返回 True。"""
        if not self._has_selected_source():
            return False
        return bool(self.scan_log_edit.text().strip()) if self._requires_scan_log() else True

    def _is_algorithm_ready(self) -> bool:
        """用户确认过算法页后才允许进入运行动作。"""
        return bool(self._algorithm_config_touched)

    def _is_auto_k0_ready(self) -> bool:
        """公共 K0 的最小前置条件：数据/扫描就绪并完成算法配置。"""
        return self._is_data_scan_ready() and self._is_algorithm_ready()

    def _is_analysis_ready(self) -> bool:
        """正式分析需要固定 K0 或已完成公共 K0。"""
        if not self._is_auto_k0_ready():
            return False
        return True

    def _update_run_controls(self) -> None:
        """按工作流前置条件统一控制运行按钮，避免右侧操作提前出现可点状态。"""
        if not hasattr(self, "auto_k0_button") or not hasattr(self, "start_button"):
            return
        running = self._thread is not None and self._thread.isRunning()
        internal_spectrum = self.analysis_method.currentData() in {'sfv4', *ANTIVIB_MODES}
        auto_ready = (not running) and self._is_auto_k0_ready() and not internal_spectrum
        analysis_ready = (not running) and self._is_analysis_ready()
        self.auto_k0_button.setEnabled(auto_ready)
        self.start_button.setEnabled(analysis_ready)
        if not hasattr(self, "run_hint_label"):
            return
        if running:
            hint = "任务运行中，参数已锁定。"
        elif not self._has_selected_source():
            hint = "先在“数据与扫描”中选择图像目录或 MAT 文件。"
        elif self._requires_scan_log() and not self.scan_log_edit.text().strip():
            hint = "非均匀采样需要先选择 scan_log。"
        elif not self._is_algorithm_ready():
            hint = "进入“算法配置”确认参数后，才启用公共 K0 和分析。"
        elif not self._is_analysis_ready():
            hint = "自动定 K0 或填写固定 K0 后，才启用正式分析。"
        elif self.analysis_method.currentData() == 'sfv4':
            hint = '使用本轮全部帧和原生像素'
        elif self.analysis_method.currentData() == CENTROID:
            hint = '原生重建，K0 填 0 自动计算。重建后可在“重心版诊断”查看三类图。'
        elif self.analysis_method.currentData() in BRIDGE_MODES:
            hint = '需要本机 MATLAB。K0 填 0 自动计算，也可输入正值（rad/μm）。'
        elif self.analysis_method.currentData() in ANTIVIB_MODES:
            hint = '前置条件已满足，确认空间采样间隔后直接开始分析。'
        else:
            hint = "前置条件已满足，可自动定 K0 或开始分析。"
        self.run_hint_label.setText(hint)

    _analysis_pages = ("plane_analysis_page", "step_analysis_page", "comparison_analysis_page")

    def _mount_analysis_page(self, name: str, page: QWidget) -> QWidget:
        index = self._analysis_pages.index(name) + 1
        placeholder = self.main_pages.widget(index)
        self.main_pages.removeWidget(placeholder)
        placeholder.deleteLater()
        self.main_pages.insertWidget(index, page)
        self._install_wheel_guards(page)
        return page

    @cached_property
    def plane_analysis_page(self):
        from app.gui.surface_analysis_page import PlaneAnalysisPage
        page = PlaneAnalysisPage()
        # 主题生效后 Qt 会把表单的建议宽度也算进滚动区。沿用原页面设置的最小
        # 宽度，把多余空间分给左侧图，不让延后创建的面板挤占画布。
        controls = page.findChild(QScrollArea)
        controls.setMaximumWidth(controls.minimumWidth())
        return self._mount_analysis_page("plane_analysis_page", page)

    @cached_property
    def step_analysis_page(self):
        from app.gui.surface_analysis_page import StepAnalysisPage
        return self._mount_analysis_page("step_analysis_page", StepAnalysisPage())

    @cached_property
    def comparison_analysis_page(self):
        from app.gui.comparison_page import ComparisonAnalysisPage
        return self._mount_analysis_page("comparison_analysis_page", ComparisonAnalysisPage())

    def _select_main_page(self, index: int) -> None:
        """切换工作台、日志和设置页面。"""
        index = max(0, min(index, self.main_pages.count() - 1))
        if 1 <= index <= len(self._analysis_pages):
            getattr(self, self._analysis_pages[index - 1])
        self.main_pages.setCurrentIndex(index)
        self.global_nav_buttons[index].setChecked(True)

    def _on_theme_changed(self, _index: int = -1) -> None:
        self._theme_mode = str(self.theme_combo.currentData())
        self._apply_theme()

    def _handle_system_color_scheme_changed(self, _scheme) -> None:
        if self._theme_mode == "system":
            self._apply_theme()

    def _apply_theme(self) -> None:
        """应用显式主题或当前系统主题。"""
        color_scheme = QGuiApplication.styleHints().colorScheme()
        resolved = resolve_theme_mode(self._theme_mode, color_scheme)
        stylesheet = build_stylesheet(resolved)
        application = QApplication.instance()
        if application is not None:
            application.setStyleSheet(stylesheet)
        else:
            self.setStyleSheet(stylesheet)


    def _build_file_row(self, edit: QLineEdit, button: QPushButton) -> QWidget:
        """创建路径输入与选择按钮的标准行，减少文件来源控件的重复布局。"""
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(edit, 1)
        layout.addWidget(button, 0)
        return row


    def _build_center_panel(self) -> QWidget:
        """
        构建中间主视图区。

        主结果对三种重建模式共用；high2g 模式下额外显示中间诊断图层。
        """
        panel = QFrame()
        panel.setObjectName("ResultWorkspace")
        panel.setMinimumSize(0, 0)
        panel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        preview_title = QLabel("结果预览")
        preview_title.setObjectName("PageTitle")
        title_row.addWidget(preview_title, 0)
        title_row.addWidget(self.analysis_mode_label, 0)
        title_row.addStretch(1)
        self._high2g_diagnostics_visible = False
        self._high2g_diagnostics_ready = False
        self.high2g_diagnostics_button = QPushButton("显示额外诊断图")
        self.high2g_diagnostics_button.clicked.connect(self._toggle_high2g_diagnostics)
        title_row.addWidget(self.high2g_diagnostics_button)
        layout.addLayout(title_row)
        self.tabs = QTabWidget()
        self.tabs.setMinimumSize(0, 0)
        self.tabs.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.tabs.tabBar().setUsesScrollButtons(True)
        self.tabs.tabBar().setElideMode(Qt.ElideRight)
        self.tabs.tabBar().setExpanding(False)
        # 页签对象始终不换，结果回调和切换事件都通过同一个缓存取得原生画布。
        self._plot_tabs = {key: QWidget() for key in self._canvas_keys}
        self.k0_tab = self._plot_tabs["k0"]
        self._pending_surface_tabs: set[str] = set()
        self.tabs.currentChanged.connect(self._render_pending_surface_tab)
        self._diagnostic_tab = self._build_diagnostic_tab()
        self._update_analysis_mode_ui()
        self.result_content_stack = QStackedWidget()
        self.result_content_stack.setMinimumSize(0, 0)
        self.result_content_stack.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.result_content_stack.addWidget(self._build_empty_results_page())
        self.result_content_stack.addWidget(self.tabs)
        layout.addWidget(self.result_content_stack, 1)
        return panel

    def _build_empty_results_page(self) -> QWidget:
        """在尚无结果时提供明确的下一步提示。"""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(8)
        layout.addStretch(1)

        title = self.empty_title = QLabel("等待扫描数据")
        title.setObjectName("EmptyStateTitle")
        title.setAlignment(Qt.AlignCenter)
        description = self.empty_description = QLabel("选择一轮图像或 MAT 数据，在“算法与运行”中开始重建")
        description.setObjectName("MutedLabel")
        description.setAlignment(Qt.AlignCenter)
        description.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(description)
        choose = self.empty_choose = QPushButton("选择数据…")
        choose.setAccessibleName("选择当前来源的扫描数据")
        choose.clicked.connect(self._choose_preview_source)
        layout.addWidget(choose, 0, Qt.AlignHCenter)
        layout.addStretch(1)
        return page


    def _choose_preview_source(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        self._select_step(0)
        if self.data_source.currentData() == "mat_file":
            self._choose_mat_file()
        else:
            self._choose_folder()

    def _build_bottom_panel(self) -> QWidget:
        """构建紧凑底部状态栏。"""
        panel = QFrame()
        panel.setObjectName("BottomStatusBar")
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(12, 4, 12, 4)
        layout.setSpacing(8)

        self.status_label = QLabel("空闲")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setMaximumWidth(260)
        self.latest_log_label = QLabel("等待任务")
        self.latest_log_label.setObjectName("LatestLogLabel")
        self.latest_log_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status_label, 0)
        layout.addWidget(self.progress, 0)
        layout.addStretch(1)
        return panel

    _canvas_keys = ("h", "h_prime", "phi0", "surface", "h_prime_surface", "comparison", "k0")

    def _mount_canvas(self, key: str, canvas):
        page = self._build_plot_tab(canvas, key)
        self._install_wheel_guards(page)
        return canvas

    @cached_property
    def h_canvas(self):
        from app.plotting.preview import HeatmapCanvas
        return self._mount_canvas("h", HeatmapCanvas(surface_style=True))

    @cached_property
    def h_prime_canvas(self):
        from app.plotting.preview import HeatmapCanvas
        return self._mount_canvas("h_prime", HeatmapCanvas(surface_style=True))

    @cached_property
    def phi0_canvas(self):
        from app.plotting.preview import HeatmapCanvas
        return self._mount_canvas("phi0", HeatmapCanvas())

    @cached_property
    def k0_canvas(self):
        from app.plotting.preview import SpectrumCanvas
        return self._mount_canvas("k0", SpectrumCanvas())

    @cached_property
    def surface_canvas(self):
        return self._mount_canvas("surface", SurfaceCanvas())

    @cached_property
    def h_prime_surface_canvas(self):
        return self._mount_canvas("h_prime_surface", SurfaceCanvas())

    @cached_property
    def comparison_canvas(self):
        return self._mount_canvas("comparison", ComparisonCanvas())

    def _build_plot_tab(self, canvas, key: str) -> QWidget:
        """为单个画布创建带工具栏和提示文本的标准 tab 容器。"""
        container = self._plot_tabs[key] if key in self._plot_tabs else QWidget()
        container.setMinimumSize(0, 0)
        container.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        tab_layout = QVBoxLayout(container)
        tab_layout.setContentsMargins(8, 8, 8, 8)
        tab_layout.setSpacing(8)

        toolbar_row = QHBoxLayout()
        toolbar_row.setContentsMargins(0, 0, 0, 0)
        toolbar_row.setSpacing(6)
        # Matplotlib 与 PyVista 的工具栏体系不同，这里只给 Matplotlib 画布挂导航栏。
        if hasattr(canvas, "figure"):
            from app.gui.plot_toolbar import PlotToolbar

            toolbar = PlotToolbar(canvas, self)
            toolbar_row.addWidget(toolbar, 1)
        else:
            reset_button = QPushButton("重置视角")
            reset_button.clicked.connect(canvas.reset_view)
            toolbar_row.addWidget(reset_button, 0)
            toolbar_row.addStretch(1)
        copy_button = QPushButton("复制视图")
        copy_button.clicked.connect(canvas.copy_current_view_to_clipboard)
        toolbar_row.addWidget(copy_button, 0)

        info_label = QLabel("预览就绪后显示当前读数。")
        info_label.setStyleSheet("color: #667085; padding: 2px 0;")
        self._plot_info_labels[key] = info_label
        canvas.set_info_callback(lambda text, layer=key: self._update_readout(layer, text))
        if key in {"h", "h_prime"}:
            canvas.set_pixel_callback(lambda payload, layer=key: self._handle_pixel_click(layer, payload))
        elif key in {"phi0", "theta", "high2g_raw", "high2g_final", "fringe_order", "final_height_phase"}:
            canvas.set_pixel_callback(lambda payload, layer=key: self._handle_profile_click(layer, payload))

        tab_layout.addLayout(toolbar_row)
        tab_layout.addWidget(canvas, 1)
        tab_layout.addWidget(info_label)
        return container

    def _convert_map_for_display(self, key: str, data: np.ndarray) -> np.ndarray:
        """把前台以相位量纲展示的图层统一从 rad 换算为 cycles。"""
        phase_like_keys = {
            "phi0",
            "theta_map",
            "final_height_phase_map",
            "high2g_raw",
            "high2g_final",
        }
        array = np.asarray(data, dtype=np.float32)
        if key in phase_like_keys:
            return (array / TAU).astype(np.float32)
        return array

    def _build_diagnostic_tab(self) -> QWidget:
        """构建结果摘要文本页。"""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        title = QLabel("结果摘要")
        title.setStyleSheet("font-weight: 600; font-size: 14px;")
        layout.addWidget(title)

        self._diagnostic_summary = QPlainTextEdit()
        self._diagnostic_summary.setReadOnly(True)
        self._diagnostic_summary.setPlaceholderText("重建完成后可查看本轮诊断")
        layout.addWidget(self._diagnostic_summary, 1)
        return container

    def _update_readout(self, layer: str, text: str) -> None:
        """同步更新右侧读数区和当前图层提示。"""
        if self.readout_label is not None:
            self.readout_label.setText(text)
        self.layer_label.setText({"h": "初始高度", "h_prime": "重建高度", "phi0": "相位 φ₀"}.get(layer, layer))
        self._plot_info_labels[layer].setText(text)

        parts = [part.strip() for part in text.split(",")]
        parsed: dict[str, str] = {}
        for part in parts:
            if "=" in part:
                key, value = part.split("=", 1)
                parsed[key.strip()] = value.strip()
        self.x_label.setText(parsed.get("x", parsed.get("k", "-")))
        self.y_label.setText(parsed.get("y", "-"))
        self.value_label.setText(parsed.get("value", parsed.get("z", parsed.get("h_prime", parsed.get("h", "-")))))

    def _choose_folder(self) -> None:
        """弹出目录选择器并写入图像目录输入框。"""
        folder = QFileDialog.getExistingDirectory(self, "选择图像文件夹")
        if folder:
            self.folder_edit.setText(folder)
            self._refresh_zero_padding_labels(self._estimate_frame_count_for_padding_labels())

    def _choose_scan_log(self) -> None:
        """弹出文件选择器并写入 scan_log 路径。"""
        path, _ = QFileDialog.getOpenFileName(self, "选择 scan_log.txt", "", "Text Files (*.txt);;All Files (*)")
        if path:
            self.scan_log_edit.setText(path)

    def _choose_mat_file(self) -> None:
        """弹出文件选择器并写入 MAT 文件路径。"""
        path, _ = QFileDialog.getOpenFileName(self, "选择 MAT 文件", "", "MAT Files (*.mat);;All Files (*)")
        if path:
            self.mat_edit.setText(path)
            self._refresh_zero_padding_labels(None)

    def _update_data_source_ui(self) -> None:
        """根据数据来源切换图像目录与 MAT 文件控件。"""
        is_mat_file = str(self.data_source.currentData()) == "mat_file"
        sfv4 = hasattr(self, 'analysis_method') and self.analysis_method.currentData() == 'sfv4'
        self.image_intensity_mode.setEnabled(not is_mat_file and not sfv4)
        self.folder_edit.setEnabled(not is_mat_file)
        self.folder_button.setEnabled(not is_mat_file)
        self.mat_edit.setEnabled(is_mat_file)
        self.mat_button.setEnabled(is_mat_file)
        self._refresh_step_states()

    def _refresh_scan_log_summary(self) -> None:
        """读取 scan_log 并在面板中展示点数与首尾样本摘要。"""
        path_text = self.scan_log_edit.text().strip()
        if not path_text:
            self.scan_log_summary_label.setText("未加载 scan_log")
            return
        try:
            positions = load_actual_positions_um(Path(path_text))
        except Exception as exc:
            self.scan_log_summary_label.setText(f"读取失败: {exc}")
            return

        head = ", ".join(f"{value:.3f}" for value in positions[:3])
        tail = ", ".join(f"{value:.3f}" for value in positions[-3:])
        self.scan_log_summary_label.setText(
            f"点数: {positions.shape[0]}\n"
            f"前3个: {head}\n后3个: {tail}"
        )

    def _update_sampling_mode_ui(self) -> None:
        """根据采样模式切换步长/scan_log 相关控件可用状态。"""
        is_nonuniform = self._requires_scan_log()
        self.sampling_mode.setCurrentIndex(0)
        self.sampling_mode.setEnabled(False)
        self.step_size.setEnabled(not is_nonuniform)
        self.scan_log_edit.setEnabled(is_nonuniform)
        self.scan_log_button.setEnabled(is_nonuniform)
        if is_nonuniform:
            self._refresh_scan_log_summary()
        else:
            self.scan_log_summary_label.setText("均匀采样模式不使用 scan_log")
        self._refresh_step_states()

    def _is_diagnostic_mode(self) -> bool:
        """当前选择 High 或 High 2G 工作流时显示诊断摘要页。"""
        return str(self.analysis_method.currentData()).strip().lower() != "normal"

    def _is_high2g_mode(self) -> bool:
        """只有 high2g 系列工作流需要显示 high2g gap 专属图层。"""
        method = str(self.analysis_method.currentData()).strip().lower()
        return method in {"high2g", "high2g-new", "high2g-64", "gfda", "gfda_1", "gfda-metro"}

    def _refresh_result_tabs(self) -> None:
        """根据当前工作流刷新结果页签。"""
        self.high2g_diagnostics_button.setVisible(self._is_high2g_mode())
        result_ready = self._result is not None and self._result.extras.get("analysis_method") in {"high2g", "high2g-new", "high2g-64", "gfda", "gfda_1", "gfda-metro"}
        self.high2g_diagnostics_button.setEnabled(result_ready)
        current_widget = self.tabs.currentWidget() if hasattr(self, "tabs") else None
        self.tabs.clear()
        display_method = self._result.extras.get('analysis_method') if self._result is not None else self.analysis_method.currentData()
        single_height = display_method in {'sfv4', *BRIDGE_MODES, *ANTIVIB_MODES}
        if not single_height:
            self.tabs.addTab(self._plot_tabs["h"], "初始高度")
        self.tabs.addTab(self._plot_tabs["h_prime"], "重建高度")
        if not single_height:
            self.tabs.addTab(self._plot_tabs["phi0"], "相位 φ₀")
            self.tabs.addTab(self._plot_tabs["surface"], "初始三维")
        self.tabs.addTab(self._plot_tabs["h_prime_surface"], "重建三维")
        if not single_height:
            self.tabs.addTab(self._plot_tabs["comparison"], "对比图")
        if not single_height or display_method in BRIDGE_MODES or self.analysis_method.currentData() in BRIDGE_MODES:
            self.tabs.addTab(self._plot_tabs["k0"], "公共 K0 频谱")
        if self._result is not None and display_method in {'gfda_1','sfv4', *BRIDGE_MODES}:
            if self._scan_trajectory_tab is not None:
                self.tabs.addTab(self._scan_trajectory_tab, '扫描路线对比')
            if display_method == 'gfda_1' and self._height_intensity_tab is not None:
                self.tabs.addTab(self._height_intensity_tab, '高度—强度')
            if display_method == CENTROID and self._bridge_diagnostics_tab is not None:
                self.tabs.addTab(self._bridge_diagnostics_tab, '重心版诊断')
        if self._is_high2g_mode() and self._high2g_diagnostics_visible:
            self.tabs.addTab(self._plot_tabs["theta"], "相干相位")
            self.tabs.addTab(self._plot_tabs["final_height_phase"], "最终高度相位")
            self.tabs.addTab(self._plot_tabs["merit"], "merit 质量图")
            self.tabs.addTab(self._plot_tabs["high2g_raw"], "连接前间隙")
            self.tabs.addTab(self._plot_tabs["high2g_final"], "连接后间隙")
            self.tabs.addTab(self._plot_tabs["fringe_order"], "条纹级次")
            self.tabs.addTab(self._plot_tabs["confidence"], "置信度图")
        if self._is_diagnostic_mode() and (not self._is_high2g_mode() or self._high2g_diagnostics_visible) and self._diagnostic_tab is not None:
            self.tabs.addTab(self._diagnostic_tab, "诊断摘要")
        if current_widget is not None:
            index = self.tabs.indexOf(current_widget)
            if index >= 0:
                self.tabs.setCurrentIndex(index)

    def _update_gfda_previews(self) -> None:
        """主结果预览使用本次正式坐标与原始图像，独立于额外诊断开关。"""
        if self._result is None:
            return
        method = self._result.extras.get('analysis_method')
        if method not in {'gfda_1', 'sfv4', *BRIDGE_MODES}:
            if self._height_intensity_tab is not None:
                self._height_intensity_tab.set_result(None, self._result)
            return
        if self._scan_trajectory_tab is None:
            from app.gui.scan_trajectory import ScanTrajectoryTab

            self._scan_trajectory_tab = ScanTrajectoryTab(self)
            self._scan_trajectory_tab.origin_button.clicked.connect(self._export_origin)
        if method in BRIDGE_MODES:
            extra = self._result.extras
            self._scan_trajectory_tab.set_positions(extra['scan_positions_raw_um'],
                extra['scan_positions_used_um'], extra['bridgev2_step_support'], method=method)
            return
        if method == 'sfv4':
            extra = self._result.extras
            support = extra['sfv4_support']
            self._scan_trajectory_tab.set_positions(extra['scan_positions_raw_um'], extra['scan_positions_used_um'],
                                                   support[:-1] & support[1:], method='sfv4')
            return
        self._scan_trajectory_tab.set_positions(
            np.asarray(self._result.extras['scan_positions_raw_um'], dtype=np.float64),
            np.asarray(self._result.extras['scan_positions_estimated_raw_um'], dtype=np.float64),
            np.asarray(self._result.extras['scan_step_confidence'], dtype=np.float64),
        )
        if self._height_intensity_tab is None:
            from app.gui.height_intensity import HeightIntensityTab

            self._height_intensity_tab = HeightIntensityTab(self)
        self._height_intensity_tab.set_result(self._analysis_cube, self._result)

    def _switch_bridge_k0(self) -> None:
        """峰值和重心的 K0 定义不同。只恢复各自的手动值，自动估计按当前数据重算。"""
        current = self.analysis_method.currentData()
        mode = current if current in BRIDGE_MODES else None
        if mode == self._bridge_k0_mode:
            return
        self._manual_k0_values[self._bridge_k0_mode] = self.fixed_k0.value() if self._manual_common_k0 else 0.
        self._bridge_k0_mode = mode
        value = self._manual_k0_values.get(mode, 0.)
        self.fixed_k0.setValue(value)
        self._manual_common_k0 = value > 0
        self._auto_k0_result = None
        self.k0_summary.hide()
        for label in (self.auto_k0_value_label, self.auto_k0_prominence_label, self.auto_k0_window_label,
                      self.auto_k0_pad_label, self.auto_k0_candidates_label):
            label.setText('-')
        if self._result is None and "k0_canvas" in vars(self):
            self.k0_canvas.clear_spectrum()

    def _update_analysis_mode_ui(self) -> None:
        """刷新当前工作流对应的结果页签。"""
        is_high2g64 = self.analysis_method.currentData() == 'high2g-64'
        is_high2g_new = self.analysis_method.currentData() == 'high2g-new'
        is_gfda1 = self.analysis_method.currentData() == 'gfda_1'
        is_antivib = self.analysis_method.currentData() in ANTIVIB_MODES
        is_sfv4 = self.analysis_method.currentData() == 'sfv4'
        is_bridge = self.analysis_method.currentData() in BRIDGE_MODES
        is_source_model = self.analysis_method.currentData() in {'sfv4','lg','lg_jpr_v02'} or is_antivib
        internal_spectrum = is_antivib or is_sfv4
        if is_sfv4 and not hasattr(self, '_pre_sfv4_intensity'):
            self._pre_sfv4_intensity = self.image_intensity_mode.currentData()
            self.image_intensity_mode.setCurrentIndex(self.image_intensity_mode.findData('mono12_uint16'))
        elif not is_sfv4 and hasattr(self, '_pre_sfv4_intensity'):
            self.image_intensity_mode.setCurrentIndex(self.image_intensity_mode.findData(self._pre_sfv4_intensity))
            del self._pre_sfv4_intensity
        self._update_data_source_ui()
        self.antivib_controls.setVisible(is_antivib)
        self.auto_k0_button.setVisible(not internal_spectrum)
        self.fixed_k0.setVisible(not internal_spectrum)
        self.k0_summary.setVisible(not internal_spectrum and (self._auto_k0_result is not None or
            (self._result is not None and bool(np.isfinite(self._result.k0_value)))))
        if hasattr(self, '_algorithm_form'):
            k0_label = self._algorithm_form.labelForField(self.fixed_k0)
            if k0_label is not None:
                k0_label.setVisible(not internal_spectrum)
        is_metro = self.analysis_method.currentData() in {'gfda-metro', 'modelfit', 'originmodelfit'}
        uses_pixel_window = is_high2g64 or is_high2g_new or is_gfda1 or is_metro or is_source_model or is_bridge
        # Metro 内核自带拟合和频谱规则，隐藏不参与计算的旧参数及标签。
        for control in (self.window_size, self.analysis_window_name, self.analysis_zero_padding_mode,
                        self.fitting, self.unwrap):
            control.setVisible(not (is_metro or is_source_model or is_bridge))
            if hasattr(self, '_algorithm_form'):
                label = self._algorithm_form.labelForField(control)
                if label is not None:
                    label.setVisible(not (is_metro or is_source_model or is_bridge))
        uses_strict_band = is_high2g_new or (is_high2g64 and self.high2g64_auto_band.isChecked())
        for name, label, data in (("fitting", "MetroPro 功率加权直线", "weighted"),
                                  ("analysis_window_name", "实际帧数原始矩形窗", "none"),
                                  ("analysis_zero_padding_mode", "按数据帧数（不补零）", "none")):
            control = getattr(self, name, None)
            if control is not None:
                control.blockSignals(True)
                control.clear()
                control.addItem(label, data)
                control.setEnabled(False)
                control.blockSignals(False)
        is_gfda = self.analysis_method.currentData() in {'gfda', 'gfda_1', 'gfda-metro'}
        is_fda = self.analysis_method.currentData() == 'fda'
        if is_high2g64:
            self.analysis_window_name.setItemText(0, '原始64帧矩形窗')
            self.analysis_zero_padding_mode.setItemText(0, '64点FFT（不补零）')
        if is_high2g_new:
            self.analysis_window_name.setItemText(0, 'Metro原始连续窗口')
            self.analysis_zero_padding_mode.setItemText(0, 'Metro N点FFT（不补零）')
        self.fixed_k0.blockSignals(True)
        if (is_fda or is_metro or is_gfda1 or is_source_model) and not hasattr(self, '_fda_previous_k0'):
            # 普通FDA只用自动K0；暂存其他工作流的手动设置，返回时完整恢复。
            self._fda_previous_k0 = (self.fixed_k0.value(), self._manual_common_k0)
            self._manual_common_k0 = False
            self.fixed_k0.setValue(0.)
        elif not (is_fda or is_metro or is_gfda1 or is_source_model) and hasattr(self, '_fda_previous_k0'):
            value, manual = self._fda_previous_k0
            self.fixed_k0.setValue(value)
            self._manual_common_k0 = manual
            del self._fda_previous_k0
        if not (is_fda or is_metro or is_gfda1 or is_source_model):
            self._switch_bridge_k0()
        self.fixed_k0.blockSignals(False)
        self.unwrap.setEnabled(not (is_gfda or is_fda or is_high2g_new or is_metro))
        self.unwrap.setItemText(self.unwrap.findData('exe'),
                               '原厂峰双向展开' if is_fda else 'GFDA连续相位展开' if is_gfda else 'EXE连续频段展开')
        self.unwrap.setItemText(self.unwrap.findData('unwrap1'), '原厂峰双向展开' if is_fda else 'unwrap1')
        if is_gfda or is_high2g_new:
            self.unwrap.setCurrentIndex(self.unwrap.findData('exe'))
        self.unwrap.setToolTip('普通FDA按原厂主峰双向展开连续功率带。' if is_fda else
                               'GFDA 使用实际坐标频谱的连续相位展开。' if is_gfda else '')
        self.fixed_k0.setEnabled(not (is_fda or is_metro or is_gfda1 or is_source_model))
        self.fixed_k0.setToolTip('LG-JPR v0.2内部学习载频，不接受手动K0。' if self.analysis_method.currentData() == 'lg_jpr_v02' else 'LG使用GFDA-1自动建立初始尺度。' if is_source_model else '普通FDA自动平均有效像素峰频率。' if is_fda else '')
        if is_antivib:
            self.fixed_k0.setToolTip('Antivib通过完整实测光谱约束直接重建，无需公共K0。')
        if is_bridge:
            rule = '功率谱主瓣重心' if self.analysis_method.currentData() == CENTROID else 'High 2G 插值峰均值'
            self.fixed_k0.setToolTip(f'填 0 按全帧{rule}自动计算，也可输入光学 K0（rad/μm）。')
        self.step_size.setToolTip('预期每帧的扫描位移，用于建立长度尺度，再估计扫描修正。' if is_gfda or is_source_model else '')
        if hasattr(self, 'step_size_label'):
            self.step_size_label.setText('名义扫描步长（μm）' if is_gfda or is_source_model else '步长（μm）')
        if hasattr(self, 'gfda_controls'):
            self.gfda_controls.set_internal_calibration(is_gfda1)
            self.gfda_controls.setVisible(is_gfda)
        self.gfda_1_controls.setVisible(is_gfda1)
        if hasattr(self, 'fda_controls'):
            self.fda_controls.setVisible(is_fda)
            self.fda_controls.setEnabled(is_fda)
        self.high2g_new_controls.setVisible(is_high2g_new)
        self.metro_controls.set_mode(str(self.analysis_method.currentData()))
        self.metro_controls.setVisible(is_metro)
        self.high2g64_auto_band.setVisible(is_high2g64)
        for control in (self.expand_active_range_checkbox, self.active_range_left_expansion_frames,
                        self.active_range_right_expansion_frames):
            control.setVisible(not uses_pixel_window)
            if hasattr(self, '_algorithm_form'):
                label = self._algorithm_form.labelForField(control)
                if label is not None:
                    label.setVisible(not uses_pixel_window)
        self.active_range_summary.setVisible(not uses_pixel_window)
        self.expand_active_range_checkbox.setEnabled(not (is_gfda or uses_pixel_window))
        expand_enabled = self.expand_active_range_checkbox.isChecked() and not (is_gfda or uses_pixel_window)
        self.active_range_left_expansion_frames.setEnabled(expand_enabled)
        self.active_range_right_expansion_frames.setEnabled(expand_enabled)
        self.window_size.setEnabled(not (is_fda or uses_strict_band or is_metro))
        name='high2g-new' if self.analysis_method.currentData() == 'high2g-new' else 'High2G-64'
        self.window_size.setToolTip(f'{name}按严格功率门限自动扩展连续频带，忽略左右点数。' if uses_strict_band else
                                   '普通FDA按功率门限取主峰连续频带，忽略左右点数。' if is_fda else '')
        self.window_size.blockSignals(True)
        if is_fda or uses_strict_band:
            if not hasattr(self, '_fda_previous_window_size'):
                self._fda_previous_window_size = self.window_size.value()
            self.window_size.setSpecialValueText('自动连续功率带')
            self.window_size.setValue(self.window_size.minimum())
        elif hasattr(self, '_fda_previous_window_size'):
            self.window_size.setSpecialValueText('')
            self.window_size.setValue(self._fda_previous_window_size)
            del self._fda_previous_window_size
        self.window_size.blockSignals(False)
        self._refresh_result_tabs()
        if hasattr(self, "analysis_mode_label"):
            label = self.analysis_method.currentText()
            auto_k0_label = "计算公共 K0"
            self.analysis_mode_label.setText(label)
            self.analysis_mode_label.setVisible(self._result is None or
                self._result.extras.get('analysis_method') == self.analysis_method.currentData())
            self.auto_k0_button.setText(auto_k0_label)
        self._update_sampling_mode_ui()
        self._refresh_step_states()
        if self._result is not None:
            self._refresh_result_identity()
            self._update_diagnostic_summary(self._result)

    def _result_method_label(self, result: AnalysisResult) -> str:
        """结果归属以计算快照为准，不能用当前下拉框替旧结果命名。"""
        method = result.extras.get("analysis_method")
        if method in BRIDGE_MODES:
            return BRIDGE_MODES[method]
        index = self.analysis_method.findData(method)
        return self.analysis_method.itemText(index) if index >= 0 else "未记录工作流"

    def _refresh_result_identity(self) -> None:
        """保留可导出的旧结果，同时明确提示切换方法后需要重新计算。"""
        if self._result is None:
            return
        label = self._result_method_label(self._result)
        if self._result.extras.get("analysis_method") == self.analysis_method.currentData():
            self.status_label.setText(f"分析完成（结果：{label}）")
        else:
            selected = self.analysis_method.currentText()
            self.status_label.setText(f"预览为 {label} 结果；重新分析后更新为 {selected}")

    def _invalidate_gfda_preview(self) -> None:
        """校正路径变更只使预览缓存失效，已有结果仍由原快照解释。"""
        self._auto_k0_result = None
        self._refresh_step_states()

    def _invalidate_fda_preview(self) -> None:
        """FDA配置改变后重新计算预览；已显示结果仍保留原分析快照。"""
        self._auto_k0_result = None
        self._mark_algorithm_configured()
        self._refresh_step_states()

    def _add_high2g_controls(self, layout: QVBoxLayout) -> None:
        self.antivib_controls = QWidget(self)
        antivib_form = QFormLayout(self.antivib_controls)
        antivib_title = QLabel('Antivib 空间网格')
        antivib_title.setObjectName('SectionTitle')
        antivib_form.addRow(antivib_title)
        self.antivib_spatial_stride = QSpinBox(self)
        self.antivib_spatial_stride.setRange(1, 256)
        self.antivib_spatial_stride.setValue(DEFAULT_SPATIAL_STRIDE)
        antivib_form.addRow('空间采样间隔（像素）', self.antivib_spatial_stride)
        note = QLabel('默认间隔32沿用已验证网格；1表示全像素。保留全部时间帧，结果按采样网格输出，不插值回填。超过工作预算时会提示调整间隔。无需计算公共K0。')
        note.setWordWrap(True)
        antivib_form.addRow(note)
        self.antivib_spatial_stride.valueChanged.connect(self._high2g_config_changed)
        layout.addWidget(self.antivib_controls)
        self.gfda_1_controls = Gfda1Controls(self)
        self.gfda_1_controls.set_step(float(self.step_size.value()))
        self.gfda_1_controls.changed.connect(self._high2g_config_changed)
        self.step_size.valueChanged.connect(self.gfda_1_controls.set_step)
        layout.addWidget(self.gfda_1_controls)
        self.high2g64_auto_band = QCheckBox('自动连续功率带（High2G-64）', self)
        self.high2g64_auto_band.setChecked(True)
        self.high2g64_auto_band.setToolTip('关闭后按Normal的主峰左右点数拟合，邻点只要求功率非零。')
        self.high2g64_auto_band.toggled.connect(self._high2g_config_changed)
        layout.addWidget(self.high2g64_auto_band)
        self.high2g_new_controls = High2GNewControls(self)
        self.high2g_new_controls.changed.connect(self._high2g_config_changed)
        layout.addWidget(self.high2g_new_controls)
        self.metro_controls = MetroControls(self)
        self.metro_controls.changed.connect(self._high2g_config_changed)
        layout.addWidget(self.metro_controls)

    def _high2g_config_changed(self) -> None:
        # 新配置改变K0候选与拟合；已有结果诊断仍使用运行时冻结的参数。
        self._auto_k0_result = None
        self._update_analysis_mode_ui()
        self._mark_algorithm_configured()

    def _update_diagnostic_summary(self, result: AnalysisResult) -> None:
        """
        刷新结果摘要文字。

        这个摘要默认不挂在主界面上，但保留函数可以让后续需要时直接复用。
        """
        if self._diagnostic_summary is None:
            return
        if result.extras.get('analysis_method') in BRIDGE_MODES:
            extra = result.extras
            scale = '手动' if extra['k0_source'] == 'manual' else '自动'
            state = '已收敛' if extra['bridgev2_converged'] else '未收敛，' + extra['bridgev2_termination']
            lines = [self._result_method_label(result), f"{scale} K0  {result.k0_value:.6f} rad/μm",
                     f"光谱幅值权重指数  {extra['bridgev2_gauge_power']}",
                     f"联合拟合  {state}（{extra['bridgev2_iterations']} 次评估）",
                     f"观测支持  {np.count_nonzero(extra['bridgev2_support'])} / {extra['frame_count']} 帧",
                     f"有效高度  {np.isfinite(result.h_prime).sum():,} / {result.h_prime.size:,} 像素",
                     f"饱和像素  {extra['bridgev2_saturated']:,}"]
            if extra['bridgev2_bridged']:
                lines.append('条纹分段，跨暗区高度依赖名义步长。')
            self._diagnostic_summary.setPlainText('\n'.join(lines))
            return
        if result.extras.get('analysis_method') == 'sfv4':
            info = result.extras['sfv4_calibration']
            selection = info['selection']
            model = {'velocity':'区间速度','spectral_spatial':'空间相移'}[selection['model']]
            lines = ['SF-V4', f"完整扫描  {result.extras['frame_count']} 帧",
                     f'有效高度  {info["finite_pixels"]:,} / {result.h_prime.size:,} 像素',
                     f'扫描轨迹  {model}']
            if 'deviance' in selection:
                v, s = selection['deviance']
                lines.append(f'留帧计数偏差  区间速度 {v:.6f}  ·  空间相移 {s:.6f}')
            self._diagnostic_summary.setPlainText('\n'.join(lines))
            return
        delta = np.asarray(result.h, dtype=np.float32) - np.asarray(result.h_prime, dtype=np.float32)
        finite_delta = delta[np.isfinite(delta)]
        if finite_delta.size > 0:
            delta_mean = float(np.mean(finite_delta))
            delta_abs_mean = float(np.mean(np.abs(finite_delta)))
            delta_min = float(np.min(finite_delta))
            delta_max = float(np.max(finite_delta))
        else:
            delta_mean = float("nan")
            delta_abs_mean = float("nan")
            delta_min = float("nan")
            delta_max = float("nan")

        available_maps = [
            key
            for key in (
                "theta_map",
                "theta_map_smoothed",
                "merit_map",
                "high2g_raw",
                "high2g_connected",
                "high2g_fit",
                "high2g_final",
                "fringe_order_map",
                "confidence_map",
                "g0_map",
                "peak_amplitude_map",
                "active_range",
                "active_ranges",
                "scan_positions_raw_um",
                "scan_positions_used_um",
                "scan_positions_monotone_um",
                "scan_step_raw_um",
                "scan_step_monotone_um",
                "scan_step_reversal_mask",
                "scan_position_correction_um",
            )
            if key in result.extras
        ]
        analysis_method = str(result.extras.get("analysis_method", "unknown"))
        result_label = {**{mode:f"{name}高度" for mode,name in ANTIVIB_MODES.items()}, "normal":"Normal斜率高度", "high":"High精细高度", "high1g":"High1G级次校正高度", "high2g":"High 2G连接高度", "high2g-new":"high2g-new连接高度", "high2g-64":"High2G-64连接高度", "gfda":"GFDA抗振高度", "gfda_1":"GFDA-1抗振高度", "lg":"LG共享互谱高度", "lg_jpr_v02":"LG-JPR v0.2高度", "fda":"普通FDA级次校正高度"}.get(analysis_method,analysis_method)
        lines = [
            f"结果模型: h（{result.extras.get('height_role', '斜率高度')}） / h_prime（{result_label}） / phi0（{result.extras.get('phase_role', 'k0处相位')}）",
            f"工作流: {analysis_method}",
            "中间图层: " + (", ".join(available_maps) if available_maps else "无"),
            f"h 形状: {result.h.shape}",
            f"h_prime 形状: {result.h_prime.shape}",
            f"phi0 形状: {result.phi0.shape}",
            f"k0_index: {result.k0_index}",
            f"k0_value: {result.k0_value:.6f}",
            f"h - h_prime 均值: {delta_mean:.6f}",
            f"|h - h_prime| 均值: {delta_abs_mean:.6f}",
            f"h - h_prime 范围: [{delta_min:.6f}, {delta_max:.6f}]",
        ]
        if result.extras.get('gfda_applied'):
            confidence = np.asarray(result.extras['scan_step_confidence'])
            lines.extend([f"GFDA：已执行，扫描参考 K0={result.extras['gfda_scan_k0']:.6f}",
                          f"观测步进：{np.count_nonzero(confidence)}/{len(confidence)}；包络外尾部为名义延拓",
                          "使用恢复扫描坐标；干涉帧强度未重采样"])
        if analysis_method in ANTIVIB_MODES:
            lines.extend([f"算法：{result.extras.get('antivib_name', ANTIVIB_MODES[analysis_method])}；内部版本：{result.extras.get('antivib_version', '-')}",
                f"后端：{result.extras.get('antivib_backend', '-')}",
                f"空间采样间隔：{result.extras.get('antivib_spatial_stride', 1)}；原始尺寸：{result.extras.get('antivib_source_shape', '-')}；输出为采样网格",
                '保留全部时间帧；轨迹为模型估计；无需公共K0；无独立粗高度和像素相位输出'])
        if analysis_method == 'lg':
            decisions = result.extras['lg_decisions']
            lines.extend([f"LG共享谱审核：{decisions['spectrum_accepted']}；额外运动审核：{decisions['motion_accepted']}",
                          '最终高度按全部原始像素独立恢复；phi0为GFDA-1初始化相位'])
        if analysis_method == 'gfda_1':
            lines.extend([f"初始前端：{result.extras['gfda_1_frontend']}",
                          f"非均匀频谱范围：{result.extras['gfda_1_spectrum_mode']}；N={result.extras['gfda_1_fft_length']}",
                          f"最终相位拟合：{result.extras['gfda_1_fit_mode']}；仅在可靠区间及前后各10帧估计步进；累计坐标不平滑"])
        if analysis_method == 'fda' and 'fda_phase_bias_rad' in result.extras:
            lines.extend([f"全场相偏：{result.extras['fda_phase_bias_rad']:.6f} rad",
                          f"共同位置偏差：{result.extras['fda_average_gap_nm']:.6f} nm",
                          f"条纹周期：{result.extras['height_period_nm']:.6f} nm"])
        self._diagnostic_summary.setPlainText("\n".join(lines))

    def _draw_optional_diagnostic_map(self, result: AnalysisResult, key: str, canvas: HeatmapCanvas, title: str) -> None:
        """
        绘制可选重建中间图层。

        如果当前结果里没有这个键，就画一张 NaN 图，
        这样 GUI 结构稳定，不会因为个别图层缺失直接报错。
        """
        data = result.extras.get(key)
        if data is None:
            data = np.full_like(result.h, np.nan, dtype=np.float32)
        canvas.draw_map(self._convert_map_for_display(key, np.asarray(data, dtype=np.float32)), title)

    def _current_source_key(self) -> tuple:
        """生成当前数据源签名，用于判断公共 K0 的有效范围缓存是否仍可复用。"""
        data_source = str(self.data_source.currentData())
        source_text = self.mat_edit.text().strip() if data_source == "mat_file" else self.folder_edit.text().strip()
        intensity_mode = str(self.image_intensity_mode.currentData()) if data_source == "image_folder" else "mat"
        sampling_mode = str(self.sampling_mode.currentData())
        scan_log_text = self.scan_log_edit.text().strip() if sampling_mode == "nonuniform" else ""
        calibration_path = self.gfda_controls.calibration_path if hasattr(self, 'gfda_controls') else None
        try:
            calibration_stamp = calibration_path.stat().st_mtime_ns if calibration_path else None
        except OSError:
            calibration_stamp = None
        # Windows 路径大小写不敏感，这里统一 casefold，避免同一路径不同大小写导致缓存误判失效。
        return (
            data_source,
            str(Path(source_text)).casefold(),
            intensity_mode,
            sampling_mode,
            str(Path(scan_log_text)).casefold() if scan_log_text else "",
            bool(self.expand_active_range_checkbox.isChecked()),
            int(self.active_range_left_expansion_frames.value()),
            int(self.active_range_right_expansion_frames.value()),
            str(self.analysis_method.currentData()), float(self.step_size.value()),
            int(self.window_size.value()), str(self.unwrap.currentData()),
            str(calibration_path), calibration_stamp,
            self.fda_controls.config() if self.analysis_method.currentData() == 'fda' else None,
            self.high2g_new_controls.config() if self.analysis_method.currentData() == 'high2g-new' else None,
            self.high2g64_auto_band.isChecked() if self.analysis_method.currentData() == 'high2g-64' else None,
            self.metro_controls.options() if self.analysis_method.currentData() in {'gfda-metro', 'modelfit', 'originmodelfit'} else None,
            self.gfda_1_controls.config() if self.analysis_method.currentData() == 'gfda_1' else None,
            self.antivib_spatial_stride.value() if self.analysis_method.currentData() in ANTIVIB_MODES else None,
        )

    def _extract_active_range_pair(self, payload: object) -> tuple[int, int] | None:
        """从 worker 结果或缓存字典里提取 1-based 有效帧范围。"""
        if payload is None:
            return None
        array = np.asarray(payload).reshape(-1)
        if array.size < 2:
            return None
        start_frame = int(array[0])
        end_frame = int(array[1])
        if start_frame <= 0 or end_frame < start_frame:
            return None
        return start_frame, end_frame

    def _cached_active_range_for_current_source(self) -> tuple[int, int] | None:
        """若公共 K0 缓存仍匹配当前数据源，则返回已确认的有效帧范围。"""
        if self.analysis_method.currentData() in {'sfv4', *BRIDGE_MODES, 'high2g-64', 'high2g-new', 'gfda_1', 'lg', 'lg_jpr_v02', *ANTIVIB_MODES, 'gfda-metro', 'modelfit', 'originmodelfit'}:
            return None
        if not isinstance(self._auto_k0_result, dict):
            return None
        if self._auto_k0_result.get("_source_key") != self._current_source_key():
            return None
        return self._extract_active_range_pair(self._auto_k0_result.get("active_range"))

    def _set_active_range_display(self, active_range: tuple[int, int] | None) -> None:
        """刷新右侧有效帧范围显示。"""
        if active_range is None:
            self.active_range_label.setText("未确认")
            self.active_frame_count_label.setText("-")
            self._refresh_zero_padding_labels(self._estimate_frame_count_for_padding_labels())
            return
        start_frame, end_frame = active_range
        self.active_range_label.setText(f"{start_frame}-{end_frame}")
        frame_count = end_frame - start_frame + 1
        self.active_frame_count_label.setText(str(frame_count))
        self._refresh_zero_padding_labels(frame_count)

    def _estimate_frame_count_for_padding_labels(self) -> int | None:
        """尽量用当前图像文件数生成补零选项标签；MAT 数据等未知情况返回 None。"""
        if hasattr(self, "active_frame_count_label"):
            active_count_text = self.active_frame_count_label.text().strip()
            if active_count_text.isdigit() and int(active_count_text) > 1:
                return int(active_count_text)
        if str(self.data_source.currentData()) != "image_folder":
            return None
        folder_text = self.folder_edit.text().strip()
        if not folder_text:
            return None
        try:
            return len(collect_image_files(Path(folder_text)))
        except Exception:
            return None

    def _refresh_zero_padding_labels(self, frame_count: int | None) -> None:
        """根据当前已知帧数刷新补零下拉显示，不改变用户已选模式。"""
        if hasattr(self, "analysis_zero_padding_mode"):
            self.analysis_zero_padding_mode.setEnabled(False)

    def _build_params(self) -> AnalysisParams:
        """从界面控件读取并校验一次分析所需参数。"""
        data_source = str(self.data_source.currentData())
        folder_text = self.folder_edit.text().strip()
        mat_text = self.mat_edit.text().strip()
        if data_source == "mat_file":
            if not mat_text:
                raise ValueError("请先选择 MAT 文件。")
            mat_path = Path(mat_text)
            folder = mat_path.parent
        else:
            if not folder_text:
                raise ValueError("请先选择图像文件夹。")
            mat_path = None
            folder = Path(folder_text)
        workflow = str(self.analysis_method.currentData())
        fixed_k0_value = float(self.fixed_k0.value())
        fixed_k0 = fixed_k0_value if workflow not in {'sfv4', 'fda', 'gfda_1', 'lg', 'lg_jpr_v02', *ANTIVIB_MODES, 'gfda-metro', 'modelfit', 'originmodelfit'} and self._manual_common_k0 and fixed_k0_value > 0.0 else None
        
        sampling_mode = str(self.sampling_mode.currentData())
        scan_log_path = None
        if sampling_mode == "nonuniform":
            scan_log_text = self.scan_log_edit.text().strip()
            if not scan_log_text:
                raise ValueError("非均匀采样模式下必须选择 scan_log.txt。")
            scan_log_path = Path(scan_log_text)
        return AnalysisParams(
            folder=folder,
            start_height=float(self.start_height.value()),
            step_size=float(self.step_size.value()),
            fixed_k0=fixed_k0,
            window_size=int(self.window_size.value()),
            fitting_method=str(self.fitting.currentData()),
            unwrap_method=str(self.unwrap.currentData()),
            window_name=str(self.analysis_window_name.currentData()),
            window_alpha=0.5,
            zero_padding_mode=str(self.analysis_zero_padding_mode.currentData()),
            data_source=data_source,
            image_intensity_mode=str(self.image_intensity_mode.currentData()) if data_source == "image_folder" else ("mono12_uint16" if workflow in {'sfv4', *BRIDGE_MODES, *ANTIVIB_MODES} else "legacy_8bit"),
            mat_path=mat_path,
            analysis_method=workflow,
            antivib_spatial_stride=int(self.antivib_spatial_stride.value()),
            gfda_calibration_path=self.gfda_controls.calibration_path if workflow in {'gfda', 'gfda-metro'} else None,
            fda_config=self.fda_controls.config(),
            high2g_new_config=self.high2g_new_controls.config(),
            metro_options=self.metro_controls.options(),
            gfda_1_config=self.gfda_1_controls.config(),
            high2g64_auto_band=self.high2g64_auto_band.isChecked(),
            sampling_mode=sampling_mode,
            scan_log_path=scan_log_path,
            sample_positions_um=None,
            active_range=self._cached_active_range_for_current_source(),
            expand_active_range=workflow not in {'sfv4', *BRIDGE_MODES, 'high2g-64', 'high2g-new', 'gfda_1', 'lg', 'lg_jpr_v02', *ANTIVIB_MODES, 'gfda-metro', 'modelfit', 'originmodelfit'} and bool(self.expand_active_range_checkbox.isChecked()),
            active_range_left_expansion_frames=int(self.active_range_left_expansion_frames.value()),
            active_range_right_expansion_frames=int(self.active_range_right_expansion_frames.value()),
        )

    def _set_running_state(self, running: bool) -> None:
        """统一控制任务按钮的启停状态。"""
        self.parameter_stack.setEnabled(not running)
        self.step_rail.setEnabled(not running)
        self.auto_k0_button.setText("自动定 K0")
        self.start_button.setText("开始分析")
        if running:
            self.auto_k0_button.setEnabled(False)
            self.start_button.setEnabled(False)
            if hasattr(self, "run_hint_label"):
                self.run_hint_label.setText("任务运行中，参数已锁定。")
        else:
            self._update_run_controls()

    def _finalize_thread(self) -> None:
        """在线程结束后清理 worker/thread 引用并恢复按钮状态。"""
        self._thread = None
        self._worker = None
        self._k0_worker = None
        self._set_running_state(False)

    def _start_analysis(self) -> None:
        """创建分析线程与 AnalysisWorker，并连接全部信号槽。"""
        if self._thread is not None and self._thread.isRunning():
            return
        if not self._is_analysis_ready():
            error_hint = self.run_hint_label.text()
            self._select_main_page(0)
            self._select_step(1 if self._is_data_scan_ready() else 0)
            QMessageBox.critical(self, "参数错误", error_hint)
            return
        try:
            params = self._build_params()
        except Exception as exc:
            self._focus_parameter_error(str(exc))
            QMessageBox.critical(self, "参数错误", str(exc))
            return

        self._result = None
        self._analysis_cube = None
        self._analysis_full_cube = None
        self.gfda_controls.set_result({})
        self.metro_controls.set_result(None)
        self._analysis_params = params
        self.export_text_button.setEnabled(False)
        self.export_figures_button.setEnabled(False)
        self.progress.setValue(0)
        self.log.clear()
        self._set_active_range_display(params.active_range)
        self.status_label.setText("正在分析")
        self.readout_group.hide()
        self.empty_title.setText("正在重建")
        self.empty_description.setText(self.analysis_method.currentText())
        self.empty_choose.hide()
        self.result_content_stack.setCurrentIndex(0)
        self._set_running_state(True)

        from app.gui.worker import AnalysisWorker
        self._thread = QThread(self)
        self._worker = AnalysisWorker(params)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.progress.setValue)
        self._worker.log.connect(self._append_log)
        self._worker.finished.connect(self._handle_finished)
        self._worker.failed.connect(self._handle_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._finalize_thread)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _start_auto_k0(self) -> None:
        """创建公共 K0 线程并启动估计任务。"""
        if self._thread is not None and self._thread.isRunning():
            return
        if not self._is_auto_k0_ready():
            error_hint = self.run_hint_label.text()
            self._select_main_page(0)
            self._select_step(1 if self._is_data_scan_ready() else 0)
            QMessageBox.critical(self, "参数错误", error_hint)
            return
        data_source = str(self.data_source.currentData())
        folder = self.folder_edit.text().strip()
        mat_text = self.mat_edit.text().strip()
        if data_source == "mat_file":
            if not mat_text:
                QMessageBox.critical(self, "参数错误", "请先选择 MAT 文件。")
                return
            folder_path = Path(mat_text).parent
            mat_path = Path(mat_text)
        else:
            if not folder:
                QMessageBox.critical(self, "参数错误", "请先选择图像文件夹。")
                return
            folder_path = Path(folder)
            mat_path = None
        sampling_mode = str(self.sampling_mode.currentData())
        workflow = str(self.analysis_method.currentData())
        scan_log_path = None
        if sampling_mode == "nonuniform":
            scan_log_text = self.scan_log_edit.text().strip()
            if not scan_log_text:
                QMessageBox.critical(self, "参数错误", "非均匀采样模式下必须选择 scan_log.txt。")
                return
            scan_log_path = Path(scan_log_text)

        # 两种 BridgeV2 都使用全部有效像素，候选比例不会参与计算。
        if workflow in BRIDGE_MODES:
            candidate_ratio = 1.0
        else:
            dialog = AutoK0Dialog(self)
            if dialog.exec() != QDialog.Accepted:
                return
            candidate_ratio = float(dialog.values()["candidate_ratio"])

        self.progress.setValue(0)
        self.log.clear()
        self._set_active_range_display(None)
        self.status_label.setText("正在自动估计 K0")
        self._set_running_state(True)

        from app.gui.worker import GlobalK0Worker
        self._thread = QThread(self)
        self._k0_worker = GlobalK0Worker(
            folder=folder_path,
            step_size=float(self.step_size.value()),
            candidate_ratio=candidate_ratio,
            # 预览参数与正式分析均固定为实际帧数矩形窗。
            window_name=str(self.analysis_window_name.currentData()),
            window_alpha=0.5,
            zero_padding_mode=str(self.analysis_zero_padding_mode.currentData()),
            expand_active_range=bool(self.expand_active_range_checkbox.isChecked()),
            active_range_left_expansion_frames=int(self.active_range_left_expansion_frames.value()),
            active_range_right_expansion_frames=int(self.active_range_right_expansion_frames.value()),
            data_source=data_source,
            image_intensity_mode=str(self.image_intensity_mode.currentData()) if data_source == "image_folder" else ("mono12_uint16" if workflow in {*BRIDGE_MODES, *ANTIVIB_MODES} else "legacy_8bit"),
            mat_path=mat_path,
            sampling_mode=sampling_mode,
            scan_log_path=scan_log_path,
            analysis_method=workflow,
            gfda_calibration_path=self.gfda_controls.calibration_path if workflow in {'gfda', 'gfda-metro'} else None,
            fda_config=self.fda_controls.config(),
            high2g_new_config=self.high2g_new_controls.config(),
            metro_options=self.metro_controls.options(),
            gfda_1_config=self.gfda_1_controls.config(),
            high2g64_auto_band=self.high2g64_auto_band.isChecked(),
            window_size=int(self.window_size.value()),
            fitting_method=str(self.fitting.currentData()),
            unwrap_method=str(self.unwrap.currentData()),
        )
        self._k0_worker.moveToThread(self._thread)
        self._thread.started.connect(self._k0_worker.run)
        self._k0_worker.progress.connect(self.progress.setValue)
        self._k0_worker.log.connect(self._append_log)
        self._k0_worker.finished.connect(self._handle_auto_k0_finished)
        self._k0_worker.failed.connect(self._handle_auto_k0_failed)
        self._k0_worker.finished.connect(self._thread.quit)
        self._k0_worker.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._finalize_thread)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _append_log(self, message: str) -> None:
        """追加完整日志，并同步刷新左侧日志与最新消息状态。"""
        self.log.appendPlainText(message)
        if hasattr(self, "rail_log") and self.rail_log is not self.log:
            self.rail_log.appendPlainText(message)
        self.latest_log_label.setText(message)

    def _focus_parameter_error(self, message: str) -> None:
        """根据错误内容定位到最可能需要修正的参数步骤。"""
        lowered = message.lower()
        if any(token in lowered for token in ("文件夹", "mat 文件", "数据源")):
            step = 0
        elif any(token in lowered for token in ("scan_log", "采样", "步长")):
            step = 0
        else:
            step = 1
        self._select_main_page(0)
        self._select_step(step)
        self.step_buttons[step].set_step_state("error")

    def _present_aux_window(self, window: QWidget) -> None:
        """仅在需要时显式呈现辅助窗口，避免重复点击时反复抢焦点。"""
        # 已经打开且处于正常显示状态时，只刷新内容，不再反复 raise/activate；
        # 这样可以明显减少主窗口与弹窗之间的焦点来回切换，降低“闪一下”的体感。
        if window.isVisible() and not window.isMinimized():
            return

        if window.isMinimized():
            window.showNormal()
        else:
            window.show()
        window.raise_()

    def _check_for_updates(self) -> None:
        """启动后台更新检查，避免网络请求阻塞 GUI。"""
        if self._update_thread is not None and self._update_thread.isRunning():
            QMessageBox.information(self, "检查更新", "已有更新任务正在运行。")
            return
        self.update_button.setEnabled(False)
        self.update_button.setText("检查中")
        self._append_log(f"正在检查更新，当前版本 {__version__}。")
        from app.gui.worker import UpdateCheckWorker
        self._start_update_worker(UpdateCheckWorker(__version__), "check")

    def _start_update_worker(self, worker: object, task: str) -> None:
        """创建更新线程；检查与下载共用同一套生命周期管理。"""
        thread = QThread(self)
        self._update_thread = thread
        self._update_worker = worker
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        if task == "check":
            worker.finished.connect(self._handle_update_check_finished)
            worker.failed.connect(self._handle_update_failed)
        else:
            worker.progress.connect(self._handle_update_download_progress)
            worker.finished.connect(self._handle_update_download_finished)
            worker.failed.connect(self._handle_download_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._finalize_update_thread)
        thread.start()

    def _finalize_update_thread(self) -> None:
        """恢复更新按钮状态并释放 worker 引用。"""
        # 检查线程退出时，确认弹窗可能已经启动了另一个下载线程。
        if self.sender() is not self._update_thread:
            return
        self._update_thread = None
        self._update_worker = None
        if hasattr(self, "update_button"):
            self.update_button.setEnabled(True)
            self.update_button.setText("检查更新")

    def _handle_update_check_finished(self, info: object) -> None:
        """展示更新检查结果，并在用户确认后下载更新包。"""
        update_info = info if isinstance(info, UpdateInfo) else None
        if update_info is None:
            QMessageBox.warning(self, "检查更新", "更新结果格式异常。")
            return
        if not update_info.update_available:
            QMessageBox.information(self, "检查更新", f"当前已是最新版本：{update_info.current_version}")
            self._append_log(f"当前已是最新版本：{update_info.current_version}")
            return
        if not update_info.download_url or not update_info.asset_name:
            button = QMessageBox.question(
                self,
                "发现新版本",
                f"发现新版本 {update_info.latest_version}，但该 Release 没有可自动下载的安装包。\n是否打开发布页面？",
            )
            if button == QMessageBox.Yes and update_info.release_url:
                QDesktopServices.openUrl(QUrl(update_info.release_url))
            return

        cached_hint = "\n本机已有完整缓存，将直接复用。" if update_info.cached_path is not None else ""
        button = QMessageBox.question(
            self,
            "发现新版本",
            (
                f"当前版本：{update_info.current_version}\n"
                f"最新版本：{update_info.latest_version}\n"
                f"安装包：{update_info.asset_name}{cached_hint}\n\n"
                "是否现在下载并安装？"
            ),
        )
        if button != QMessageBox.Yes:
            self._append_log(f"发现新版本 {update_info.latest_version}，用户暂不更新。")
            return
        self.update_button.setEnabled(False)
        self.update_button.setText("下载中")
        self._append_log(f"开始下载更新包：{update_info.asset_name}")
        from app.gui.worker import UpdateDownloadWorker
        self._start_update_worker(UpdateDownloadWorker(update_info), "download")

    def _handle_update_download_progress(self, percent: int) -> None:
        """刷新更新下载进度。"""
        value = max(0, min(int(percent), 100))
        self.update_button.setText(f"下载 {value}%")

    def _handle_update_download_finished(self, path: object) -> None:
        """下载完成后运行安装器。"""
        installer_path = Path(path)
        self._append_log(f"更新包已就绪：{installer_path}")
        button = QMessageBox.question(
            self,
            "更新包已就绪",
            "安装器已下载完成。是否现在运行安装器并关闭当前程序？",
        )
        if button == QMessageBox.Yes:
            # 安装器及其启动的新版本必须重新解压，不能复用旧进程退出后会删除的 _MEI 目录。
            environment = QProcessEnvironment.systemEnvironment()
            environment.insert("PYINSTALLER_RESET_ENVIRONMENT", "1")
            process = QProcess()
            process.setProgram(str(installer_path))
            process.setProcessEnvironment(environment)
            started = process.startDetached()
            if started:
                QApplication.quit()
            else:
                QMessageBox.warning(self, "启动失败", f"无法启动安装器：{installer_path}")

    def _handle_update_failed(self, message: str) -> None:
        """展示更新失败原因。"""
        QMessageBox.warning(self, "检查更新失败", message)
        self._append_log(f"检查更新失败：{message}")

    def _handle_download_failed(self, message: str) -> None:
        self._append_log(f"下载更新包失败：{message}")
        QMessageBox.warning(self, "下载更新包失败", message)

    def closeEvent(self, event) -> None:
        """关闭主窗口前停止 PyVista 渲染并释放 VTK/OpenGL 资源。"""
        if self._origin_exporting is not None:
            self.status_label.setText("Origin 工程仍在保存，请等待完成后再关闭。")
            event.ignore()
            return
        # 只访问已缓存的实例，关闭窗口时不能为了清理去初始化未使用的 OpenGL 页面。
        for page_name in MainWindow._analysis_pages:
            page = vars(self).get(page_name)
            if page is not None and page._analysis_thread is not None:
                page.status_label.setText('分析仍在运行，请等待完成后再关闭窗口。')
                event.ignore()
                return
        if self._thread is not None and self._thread.isRunning():
            self.status_label.setText('分析仍在运行，请等待完成后再关闭窗口。')
            event.ignore()
            return
        for canvas_name in ("surface_canvas", "h_prime_surface_canvas", "comparison_canvas"):
            canvas = vars(self).get(canvas_name)
            if canvas is not None and hasattr(canvas, "shutdown"):
                canvas.shutdown()
        self.gfda_controls.close_diagnostics()
        self.metro_controls.close_diagnostics()
        if getattr(self, "_model_pixel_window", None) is not None:
            self._model_pixel_window.close()
        if getattr(self, "_jpr_pixel_window", None) is not None:
            self._jpr_pixel_window.close()
        if getattr(self, "_antivib_pixel_window", None) is not None:
            self._antivib_pixel_window.close()
        for page_name in MainWindow._analysis_pages:
            page = vars(self).get(page_name)
            if page is not None and hasattr(page, "shutdown"):
                page.shutdown()
        super().closeEvent(event)

    def _toggle_high2g_diagnostics(self) -> None:
        """仅在用户请求时创建并绘制诊断图，每次新结果默认关闭。"""
        if not self._is_high2g_mode() or self._result is None or self._result.extras.get("analysis_method") not in {"high2g", "high2g-new", "high2g-64", "gfda", "gfda_1", "gfda-metro"}:
            return
        if not self._high2g_diagnostics_visible:
            if not self._high2g_diagnostics_ready:
                from app.plotting.preview import HeatmapCanvas
                self.theta_canvas = HeatmapCanvas()
                self._plot_tabs["theta"] = self._build_plot_tab(self.theta_canvas, "theta")
                self.final_height_phase_canvas = HeatmapCanvas()
                self._plot_tabs["final_height_phase"] = self._build_plot_tab(self.final_height_phase_canvas, "final_height_phase")
                self.merit_canvas = HeatmapCanvas()
                self._plot_tabs["merit"] = self._build_plot_tab(self.merit_canvas, "merit")
                self.high2g_raw_canvas = HeatmapCanvas()
                self._plot_tabs["high2g_raw"] = self._build_plot_tab(self.high2g_raw_canvas, "high2g_raw")
                self.high2g_final_canvas = HeatmapCanvas()
                self._plot_tabs["high2g_final"] = self._build_plot_tab(self.high2g_final_canvas, "high2g_final")
                self.fringe_order_canvas = HeatmapCanvas()
                self._plot_tabs["fringe_order"] = self._build_plot_tab(self.fringe_order_canvas, "fringe_order")
                self.confidence_canvas = HeatmapCanvas()
                self._plot_tabs["confidence"] = self._build_plot_tab(self.confidence_canvas, "confidence")
                self._high2g_diagnostics_ready = True
            analysis_result = self._result
            self._draw_optional_diagnostic_map(analysis_result, "theta_map", self.theta_canvas, "Coherece(in units of phase, cycles)")
            self._draw_optional_diagnostic_map(
                analysis_result,
                "final_height_phase_map",
                self.final_height_phase_canvas,
                "Final Height Map (in units of phase, cycles)",
            )
            self._draw_optional_diagnostic_map(analysis_result, "merit_map", self.merit_canvas, "merit_map（局部质量）")
            self._draw_optional_diagnostic_map(
                analysis_result,
                "high2g_raw",
                self.high2g_raw_canvas,
                "Disconnected high2g gap (cycles)",
            )
            self._draw_optional_diagnostic_map(
                analysis_result,
                "high2g_final",
                self.high2g_final_canvas,
                "Final high2g gap (cycles)",
            )
            self._draw_optional_diagnostic_map(
                analysis_result,
                "fringe_order_map",
                self.fringe_order_canvas,
                "Fringe Order Map",
            )
            self._draw_optional_diagnostic_map(
                analysis_result,
                "confidence_map",
                self.confidence_canvas,
                "confidence_map（置信度）",
            )
        self._high2g_diagnostics_visible = not self._high2g_diagnostics_visible
        self.high2g_diagnostics_button.setText("隐藏额外诊断图" if self._high2g_diagnostics_visible else "显示额外诊断图")
        self._refresh_result_tabs()
        if self._high2g_diagnostics_visible:
            self.tabs.setCurrentWidget(self._plot_tabs["theta"])

    def _handle_finished(self, result: object) -> None:
        """
        分析完成后的 GUI 刷新入口。

        刷新当前模式主结果及可用的诊断图层。
        """
        analysis_result = AnalysisResult.coerce(result)
        # 刷新页签会发出 currentChanged，先撤销上一批未绘制任务。
        self._pending_surface_tabs.clear()
        for name in ("surface_canvas", "h_prime_surface_canvas", "comparison_canvas"):
            canvas = vars(self).get(name)
            jobs = getattr(canvas, "_surface_jobs", None)
            if jobs is not None:
                jobs.cancel()
        self._result = analysis_result
        self.readout_group.show()
        self.analysis_mode_label.setVisible(analysis_result.extras.get('analysis_method') == self.analysis_method.currentData())
        self.k0_summary.setVisible(bool(np.isfinite(analysis_result.k0_value)) and self.analysis_method.currentData() not in {'sfv4', *ANTIVIB_MODES})
        self.gfda_controls.set_result(analysis_result.to_mapping())
        self.metro_controls.set_result(analysis_result)
        if np.isfinite(analysis_result.k0_value):
            self._show_automatic_common_k0(analysis_result.k0_value)
            self.auto_k0_value_label.setText(f"{analysis_result.k0_value:.6f}")
        self._analysis_cube = self._worker.last_cube if self._worker is not None else None
        self._analysis_full_cube = (self._worker.last_full_cube if self._worker is not None
            and analysis_result.extras.get('analysis_method') == 'high2g-new' else None)
        self._update_gfda_previews()
        self.result_content_stack.setCurrentWidget(self.tabs)
        self._refresh_result_identity()
        self.export_text_button.setEnabled(True)
        self.export_figures_button.setEnabled(True)
        result_method = self._result_method_label(analysis_result)
        grid_note = (f"；空间间隔{analysis_result.extras.get('antivib_spatial_stride',1)}，采样网格"
                     if analysis_result.extras.get('analysis_method') in ANTIVIB_MODES else '')
        self.h_prime_canvas.draw_map(analysis_result.h_prime, f"重建高度 · {result_method}{grid_note}")
        bridge = analysis_result.extras.get('analysis_method') in BRIDGE_MODES
        if bridge:
            self.k0_canvas.draw_spectrum(analysis_result.extras['bridgev2_k_axis'],
                analysis_result.extras['bridgev2_spectrum'], analysis_result.k0_index,
                f'{result_method} 联合拟合光谱幅值', k0_value=analysis_result.k0_value)
            if analysis_result.extras.get('bridgev2_backend') == 'python':
                if self._bridge_diagnostics_tab is None:
                    from app.gui.bridge_diagnostics import BridgeDiagnosticsTab
                    self._bridge_diagnostics_tab = BridgeDiagnosticsTab(self)
                    self._bridge_diagnostics_tab.origin_button.clicked.connect(self._export_origin)
                params = self._analysis_params
                label = '本轮扫描'
                if params is not None:
                    label = self._origin_sample_name(params) or label
                self._bridge_diagnostics_tab.set_result(analysis_result, label)
        elif analysis_result.extras.get('analysis_method') != 'sfv4':
            self.h_canvas.draw_map(analysis_result.h, str(analysis_result.extras.get("height_role", "Height")))
            self.phi0_canvas.draw_map(self._convert_map_for_display("phi0", analysis_result.phi0),
            "无独立像素相位输出" if analysis_result.extras.get('analysis_method') in {'lg_jpr_v02', *ANTIVIB_MODES} else
            "LG初始化相位 (cycles)" if analysis_result.extras.get('analysis_method') == 'lg' else
            "模型拟合相位 (cycles)" if analysis_result.extras.get("model_applied") else "Phase Profile (cycles)")
        self._high2g_diagnostics_visible = False
        self.high2g_diagnostics_button.setText("显示额外诊断图")
        self._refresh_result_tabs()
        if analysis_result.extras.get('analysis_method') in {'sfv4', *ANTIVIB_MODES}:
            self.tabs.setCurrentWidget(self._plot_tabs['h_prime'])
            self.auto_k0_value_label.setText('无需公共K0')
        if bridge:
            self.tabs.setCurrentWidget(self._plot_tabs['h_prime'])
        self._pending_surface_tabs = ({"h_prime_surface"} if bridge or analysis_result.extras.get("analysis_method") == "sfv4"
                                      else {"surface", "h_prime_surface", "comparison"})
        self._render_pending_surface_tab(self.tabs.currentIndex())
        self._update_diagnostic_summary(analysis_result)
        self._set_active_range_display(self._extract_active_range_pair(analysis_result.extras.get("active_range")))
        self._refresh_step_states()
        self._append_log("结果预览已更新。")

    def _render_pending_surface_tab(self, index: int) -> None:
        """仅为当前页签构建全分辨率网格；新结果覆盖尚未绘制的旧结果。"""
        page = self.tabs.widget(index)
        # 仅预览 K0 时也可以切到其他空白图层，仍需提供与原版相同的画布和工具栏。
        if page is not None and self.tabs.isVisible() and page.layout() is None:
            name = next((key for key in self._canvas_keys if self._plot_tabs[key] is page), None)
            if name is not None:
                getattr(self, name + "_canvas")
        if self._result is None:
            return
        key = next((name for name in self._pending_surface_tabs
                    if self._plot_tabs[name] is page), None)
        if key is None:
            return
        result = self._result
        if key == "surface":
            self.surface_canvas.draw_surface(result.h, "h（三维，斜率高度）")
        elif key == "h_prime_surface":
            self.h_prime_surface_canvas.draw_surface(result.h_prime, "h_prime（三维，最终高度）")
        else:
            self.comparison_canvas.draw_comparison(
                result.h, result.h_prime,
                f"粗高度 vs {result.extras.get('analysis_mode', '')} 最终高度",
            )
        self._pending_surface_tabs.remove(key)

    def _handle_auto_k0_finished(self, result: dict) -> None:
        """处理公共 K0 成功结果并刷新相关 UI。"""
        result["_source_key"] = self._current_source_key()
        self._auto_k0_result = result
        self.k0_summary.setVisible(True)
        active_range = self._extract_active_range_pair(result.get("active_range"))
        self._set_active_range_display(active_range)
        # 主动请求自动计算成功后，采用新结果；计算失败不改动手动值。
        self._manual_common_k0 = False
        self.fixed_k0.setToolTip("自动公共K0；手动修改后使用输入值，再次自动计算成功后恢复自动。")
        self._show_automatic_common_k0(float(result["k0_value"]))
        self.auto_k0_value_label.setText(f"{float(result['k0_value']):.6f}")
        self.auto_k0_prominence_label.setText(f"{float(result['peak_prominence']):.6f}")
        self.auto_k0_window_label.setText(str(result["window_name"]))
        self.auto_k0_pad_label.setText(str(result.get("zero_padding_mode", "-")))
        self.auto_k0_candidates_label.setText(str(int(result["candidate_count"])))
        spectrum_title = ('LG-JPR v0.2初始化载频（联合拟合前）'
            if result.get('analysis_method') == 'lg_jpr_v02' else "公共 K0（有效像素插值峰均值）")
        if result.get('analysis_method') in BRIDGE_MODES:
            mode = result['analysis_method']
            rule = '功率谱主瓣重心' if mode == CENTROID else '有效像素插值峰均值'
            spectrum_title = f'{BRIDGE_MODES[mode]} · {rule}'
        self.k0_canvas.draw_spectrum(result["k_axis"], result["spectrum"], int(result["peak_index"]), spectrum_title, k0_value=float(result["k0_value"]))
        self.result_content_stack.setCurrentWidget(self.tabs)
        self.tabs.setCurrentWidget(self.k0_tab)
        self.status_label.setText("公共 K0 已就绪")
        self._refresh_step_states()
        self._append_log(f"公共 K0 = {float(result['k0_value']):.6f}")

    def _mark_common_k0_manual(self, value: float) -> None:
        self._manual_common_k0 = value > 0
        if self.analysis_method.currentData() in BRIDGE_MODES:
            self.fixed_k0.setToolTip('手动光学 K0（rad/μm），设为 0 恢复全帧自动计算。')
            return
        self.fixed_k0.setToolTip("手动公共K0：High1G / High 2G / GFDA 使用此值；GFDA 同时据此建立扫描尺度，设为0恢复自动。" if value > 0 else "自动统计有效像素的公共K0。")

    def _show_automatic_common_k0(self, value: float) -> None:
        """计算结果写回不能伪装成用户编辑，也不能覆盖已有手动值。"""
        if self._manual_common_k0:
            return
        self.fixed_k0.blockSignals(True)
        self.fixed_k0.setValue(value)
        self.fixed_k0.blockSignals(False)

    def _handle_pixel_coordinates(self, layer: str, x: int, y: int) -> None:
        """手工坐标与热图点击共用同一分析及刷新路径。"""
        self._handle_pixel_click(layer, {"x": float(x), "y": float(y)})

    def _handle_pixel_click(self, layer: str, payload: dict[str, float]) -> None:
        """响应热图点击，打开并刷新单像素分析窗口。"""
        if self._analysis_cube is None or self._analysis_params is None:
            return
        x = int(round(payload.get("x", 0.0)))
        y = int(round(payload.get("y", 0.0)))
        x = max(0, min(x, self._analysis_cube.shape[1] - 1))
        y = max(0, min(y, self._analysis_cube.shape[0] - 1))

        if self._result is not None and self._result.extras.get('analysis_method') in {'sfv4', *BRIDGE_MODES, *ANTIVIB_MODES}:
            from app.gui.antivib_diagnostics import AntivibPixelWindow
            if getattr(self, '_antivib_pixel_window', None) is None:
                self._antivib_pixel_window = AntivibPixelWindow(self)
                self._antivib_pixel_window.coordinates_changed.connect(self._handle_pixel_coordinates)
            self._antivib_pixel_window.update_model(self._analysis_cube,self._result,x,y,layer)
            self._present_aux_window(self._antivib_pixel_window)
            return

        if self._result is not None and self._result.extras.get('analysis_method') == 'lg_jpr_v02':
            from app.gui.jpr_diagnostics import JprPixelWindow
            if getattr(self, '_jpr_pixel_window', None) is None:
                self._jpr_pixel_window = JprPixelWindow(self)
                self._jpr_pixel_window.coordinates_changed.connect(self._handle_pixel_coordinates)
            self._jpr_pixel_window.update_model(self._analysis_cube,self._result,x,y,layer)
            self._present_aux_window(self._jpr_pixel_window)
            return

        if self._result is not None and self._result.extras.get('model_applied'):
            if getattr(self, '_model_pixel_window', None) is None:
                from app.gui.model_diagnostics import ModelPixelWindow
                self._model_pixel_window = ModelPixelWindow(self)
                self._model_pixel_window.coordinates_changed.connect(self._handle_pixel_coordinates)
            self._model_pixel_window.update_model(self._analysis_cube, self._result, x, y, layer)
            self._present_aux_window(self._model_pixel_window)
            return

        global_k0_value = None
        if self._result is not None:
            if isinstance(self._result, AnalysisResult):
                global_k0_value = float(self._result.k0_value)
            elif isinstance(self._result, dict) and "k0_value" in self._result:
                global_k0_value = float(self._result["k0_value"])

        if self._pixel_window is None:
            from app.gui.pixel_window import PixelAnalysisWindow
            self._pixel_window = PixelAnalysisWindow(self)
            self._pixel_window.coordinates_changed.connect(self._handle_pixel_coordinates)
        self._pixel_window.set_image_shape(*self._analysis_cube.shape[:2])
        self._present_aux_window(self._pixel_window)

        analysis = build_pixel_analysis(
            intensity_data=self._analysis_cube,
            analysis_method=self._analysis_params.analysis_method,
            x=x,
            y=y,
            step_size=self._analysis_params.step_size,
            start_height=self._analysis_params.start_height + ((self._analysis_params.active_range[0] - 1) * self._analysis_params.step_size if self._analysis_params.analysis_method != 'fda' and self._analysis_params.active_range is not None and self._analysis_params.sample_positions_um is None else 0.0),
            unwrap_method=self._analysis_params.unwrap_method,
            window_size=self._analysis_params.window_size,
            fitting_method=self._analysis_params.fitting_method,
            global_k0_value=global_k0_value,
            maximum_scan_value=4095.0 if self._analysis_params.image_intensity_mode == "mono12_uint16" else 255.0,
            fda_config=self._analysis_params.fda_config,
            high2g_new_config=self._analysis_params.high2g_new_config,
            high2g64_auto_band=self._analysis_params.high2g64_auto_band,
            sample_positions_um=self._analysis_params.sample_positions_um,
            gfda_result=(self._result.to_mapping() if self._result is not None
                         and self._result.extras.get('gfda_applied') else None),
            window_name=self._analysis_params.window_name,
            window_alpha=self._analysis_params.window_alpha,
            zero_padding_mode=self._analysis_params.zero_padding_mode,
        )
        self._pixel_window.update_analysis(
            payload=analysis,
            layer_name=layer,
            fitting_method=self._analysis_params.fitting_method,
            unwrap_method='原厂峰双向展开' if self._analysis_params.analysis_method == 'fda' else self._analysis_params.unwrap_method,
            gfda_applied=bool(self._result is not None and self._result.extras.get('gfda_applied')),
        )

    def _handle_profile_click(self, layer: str, payload: dict[str, float]) -> None:
        """响应 high2g 诊断图层点击，弹出剖面窗口联查相位与级次。"""
        if self._result is None:
            return

        layer_sources: dict[str, np.ndarray | None] = {
            "fringe_order": self._result.extras.get("fringe_order_map"),
            "phi0": self._result.phi0,
            "theta": self._result.extras.get("theta_map"),
            "final_height_phase": self._result.extras.get("final_height_phase_map"),
            "high2g_raw": self._result.extras.get("high2g_raw"),
            "high2g_final": self._result.extras.get("high2g_final"),
        }
        source_map = layer_sources.get(layer)
        if source_map is None:
            return

        layer_key_map = {
            "fringe_order": "fringe_order_map",
            "phi0": "phi0_map",
            "theta": "theta_map",
            "final_height_phase": "final_height_phase_map",
            "high2g_raw": "high2g_raw",
            "high2g_final": "high2g_final",
        }

        data = np.asarray(source_map, dtype=np.float32)
        x = int(round(payload.get("x", 0.0)))
        y = int(round(payload.get("y", 0.0)))
        x = max(0, min(x, data.shape[1] - 1))
        y = max(0, min(y, data.shape[0] - 1))

        diagnostic_maps = {
            key: np.asarray(self._result.extras[key], dtype=np.float32)
            for key in (
                "high2g_raw",
                "high2g_final",
                "merit_map",
                "confidence_map",
                "theta_map",
                "theta_map_smoothed",
                "final_height_phase_map",
                "peak_amplitude_map",
            )
            if key in self._result.extras
        }
        # `phi0` 是结果对象主字段，不在 extras 里；这里显式补进去，便于和 high2g gap 图层联查。
        diagnostic_maps["phi0_map"] = np.asarray(self._result.phi0, dtype=np.float32)

        if self._fringe_profile_window is None:
            from app.gui.fringe_profile_window import FringeProfileWindow
            self._fringe_profile_window = FringeProfileWindow(self)
        self._fringe_profile_window.update_profiles(
            data,
            x=x,
            y=y,
            layer_key=layer_key_map.get(layer, "fringe_order_map"),
            diagnostic_maps=diagnostic_maps,
        )
        self._present_aux_window(self._fringe_profile_window)

    def _handle_failed(self, message: str) -> None:
        """处理分析失败：更新状态、弹窗并记录日志。"""
        self.empty_title.setText("重建未完成")
        self.empty_description.setText("检查运行日志中的原因，调整输入或参数后重新运行")
        self.empty_choose.show()
        self.status_label.setText("分析失败")
        QMessageBox.critical(self, "分析失败", message)
        self._append_log(f"错误：{message}")

    def _handle_auto_k0_failed(self, message: str) -> None:
        """处理公共 K0 失败：更新状态、弹窗并记录日志。"""
        self.status_label.setText("公共 K0 失败")
        QMessageBox.critical(self, "公共 K0 失败", message)
        self._append_log(f"错误：{message}")

    @staticmethod
    def _origin_sample_name(params) -> str:
        if params.data_source == "mat_file" and params.mat_path:
            return Path(params.mat_path).stem
        folder = Path(params.folder)
        if folder.name.lower().startswith("round"):
            return f"{folder.parent.name}_{folder.name}"
        return folder.name

    def _export_origin(self) -> None:
        if self._origin_exporting is not None or self._result is None:
            return
        from app.gui.origin_export import OriginExport
        from app.plotting.origin_data import collect_profiles

        route = self._scan_trajectory_tab
        if route is None or route.trajectory is None:
            QMessageBox.warning(self, "Origin 工程", "当前结果没有有效扫描路线。")
            return
        centroid = self._result.extras.get("bridgev2_backend") == "python"
        name = "扫描路线与重心版诊断" if centroid else "扫描路线"
        params = self._analysis_params
        if params:
            name = f"{self._origin_sample_name(params)}_{name}"
        if centroid:
            name += f"_K0为{self._result.k0_value:.7g}"
        destination = getattr(self, "_last_origin_dir", Path.home()) / f"{name}.opju"
        filename, _ = QFileDialog.getSaveFileName(self, "选择 Origin 工程保存位置", str(destination), "Origin 工程 (*.opju)")
        if not filename:
            return
        target = Path(filename)
        if target.suffix.lower() != ".opju":
            target = Path(filename + ".opju")
            if target.exists() and QMessageBox.question(self, "覆盖工程", f"是否覆盖 {target.name}？") != QMessageBox.Yes:
                return
        try:
            options = self._bridge_diagnostics_tab.figure_options() if centroid else None
            profiles = collect_profiles(route.axes, result=self._result, options=options)
        except (ValueError, KeyError, IndexError) as exc:
            QMessageBox.warning(self, "Origin 数据准备失败", str(exc))
            return
        self._origin_exporting = OriginExport(target, profiles, self)
        self._origin_exporting.finished.connect(self._origin_finished)
        self._origin_exporting.start()

    def _origin_finished(self) -> None:
        job = self._origin_exporting
        self._origin_exporting = None
        job.progress.close()
        job.progress.deleteLater()
        job.deleteLater()
        if job.error:
            self._append_log(f"Origin 工程导出失败，{job.error}")
            QMessageBox.warning(self, "Origin 工程导出失败", job.error)
        else:
            self._last_origin_dir = job.path.parent
            self._append_log(f"已导出 Origin 工程 {job.path}，共 {len(job.profiles)} 幅可编辑图。")

    def _export_text(self) -> None:
        """弹出数据导出对话框并执行文本导出。"""
        # 导出依赖的是“分析结果 + 参数快照”，不应该依赖已结束线程里的 worker 实例。
        # 否则线程一收尾把 `_worker` 清空后，导出按钮虽然还亮着，点击却会直接失效。
        if self._analysis_params is None or self._result is None:
            return
        options = [
            ("h", "h 数据"),
            ("h_prime", "h_prime 数据"),
            ("phi0", "phi0 数据"),
        ]
        if self._result.extras.get('analysis_method') in {'sfv4', *BRIDGE_MODES}:
            options = [('h_prime', self._result_method_label(self._result) + ' 原生高度（nm）'),
                       ('scan_positions_raw_um', '名义扫描坐标（μm）'),
                       ('scan_positions_used_um', '估计扫描坐标（μm）'),
                       ('scan_step_used_um', '估计步长（μm）'),
                       ('scan_position_correction_um', '扫描坐标修正（μm）')]
        elif self._result.extras.get('analysis_method') in ANTIVIB_MODES:
            options = [
                ('h_prime', 'Antivib 最终高度（nm，采样网格）'),
                ('scan_positions_raw_um', '名义扫描坐标（μm）'),
                ('scan_positions_used_um', 'Antivib 恢复坐标（μm）'),
                ('scan_step_used_um', 'Antivib 恢复步长（μm）'),
                ('scan_position_correction_um', '扫描坐标修正（μm）'),
            ]
        if self._result.extras.get('gfda_applied'):
            options.extend([
                ('scan_positions_raw_um', '名义扫描坐标（μm）'),
                ('scan_positions_estimated_raw_um', '平滑前估计坐标（μm）'),
                ('scan_positions_used_um', 'GFDA 使用坐标（μm）'),
                ('scan_step_used_um', 'GFDA 使用步进（μm）'),
                ('scan_step_confidence', '扫描步进置信度'),
                ('scan_phase_estimated_rad', '扫描相位步进（rad）'),
                ('scan_position_correction_um', '扫描坐标修正（μm）'),
            ])
        if self._result.extras.get('model_applied'):
            options.extend([
                ('scan_positions_raw_um', '名义扫描坐标（μm）'),
                ('scan_positions_used_um', '模型使用坐标（μm）'),
                ('scan_step_used_um', '模型使用步进（μm）'),
                ('scan_step_confidence', '模型帧置信量（M项）'),
                ('scan_position_correction_um', '扫描坐标修正（μm）'),
            ])
        dialog = ExportSelectionDialog(
            "选择导出数据",
            options,
            self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        selected_keys = dialog.selected_keys()
        if not selected_keys:
            return
        session = AnalysisSession(self._analysis_params)
        display_names = dict(options)
        target_paths: dict[str, Path] = {}
        # 先逐个收集文件保存路径；只有所有目标都确认后才真正落盘，避免半途取消留下半套结果。
        for selected_key in selected_keys:
            default_name = session.text_export_filename(self._result, selected_key)
            suggested_path = str(self._analysis_params.folder / default_name)
            save_path, _ = QFileDialog.getSaveFileName(
                self,
                f"保存 {display_names.get(selected_key, selected_key)}",
                suggested_path,
                "Text Files (*.txt);;All Files (*)",
            )
            if not save_path:
                return
            target_paths[selected_key] = Path(save_path)
        paths = session.export_text_results(
            self._result,
            self._analysis_params.folder,
            selected_keys=selected_keys,
            target_paths=target_paths,
        )
        self._append_log(f"数据已导出：{', '.join(str(path) for path in paths.values())}")

    def _export_figures(self) -> None:
        """弹出图片导出对话框并执行图片导出。"""
        # 图片导出同样只依赖当前结果本身，不需要仍然持有后台 worker。
        if self._result is None:
            return
        figure_options = [
            ("h_2d", "h 二维图"),
            ("h_prime_2d", "h_prime 二维图"),
            ("h_prime_3d", "h_prime 三维图"),
            ("phi0_2d", "phi0 二维图"),
        ]
        if self._result.extras.get('analysis_method') in {'sfv4', *BRIDGE_MODES}:
            label = self._result_method_label(self._result)
            figure_options = [('h_prime_2d', label + ' 二维高度图'), ('h_prime_3d', label + ' 三维高度图')]
            if self._result.extras.get('bridgev2_backend') == 'python':
                from app.plotting.bridge_diagnostics import FIGURE_LABELS
                figure_options.extend(FIGURE_LABELS.items())
        elif self._result.extras.get('analysis_method') in ANTIVIB_MODES:
            figure_options = [('h_prime_2d', 'Antivib 最终高度二维图'),
                              ('h_prime_3d', 'Antivib 最终高度三维图')]
        dialog = ExportSelectionDialog(
            "选择导出图片",
            figure_options,
            self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        selected_keys = dialog.selected_keys()
        if not selected_keys:
            return
        folder = QFileDialog.getExistingDirectory(self, "选择图片输出文件夹")
        if not folder:
            return
        # 直接调用统一图片导出函数，让导出能力与线程 worker 解耦。
        from app.plotting.paper import save_paper_figures
        options = {}
        if self._result.extras.get('bridgev2_backend') == 'python' and self._bridge_diagnostics_tab is not None:
            options["bridge_options"] = self._bridge_diagnostics_tab.figure_options()
        paths = save_paper_figures(self._result, Path(folder), selected_keys=selected_keys, **options)
        self._append_log(f"图片已导出：{', '.join(str(path) for path in paths.values())}")
