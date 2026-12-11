"""对比分析的文件输入及轮廓参数控件。"""
from __future__ import annotations

from contextlib import ExitStack
from enum import IntEnum
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from app.core.height_comparison import ComparisonData, ProfilePath
from app.gui.comparison_leveling_controls import ComparisonLevelingControls
from app.gui.widgets import SectionHeader


class ProfileMode(IntEnum):
    ROW = 0
    COLUMN = 1
    LINE = 2


class ComparisonControls(QFrame):
    inputs_changed = Signal()
    profile_changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName('AnalysisControlPanel')
        self.setProperty('comparisonPanel', True)
        self.setMinimumWidth(320)
        self.file_edits: list[QLineEdit] = []
        self.factors: list[QDoubleSpinBox] = []
        self.file_groups: list[QGroupBox] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(SectionHeader('对比分析'))
        for letter in ('A', 'B'):
            group = QGroupBox(f'数据 {letter}')
            group.setObjectName('SurfaceControlGroup')
            form = QFormLayout(group)
            edit = QLineEdit()
            edit.setPlaceholderText('选择高度 .txt 文件')
            edit.setAccessibleName(f'数据 {letter} 高度文件')
            edit.textChanged.connect(self.inputs_changed)
            edit.textChanged.connect(edit.setToolTip)
            button = QPushButton('选择')
            button.setAccessibleName(f'选择数据 {letter} 高度文件')
            button.clicked.connect(lambda checked=False, field=edit: self._choose_file(field))
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(edit, 1)
            row_layout.addWidget(button)
            form.addRow('高度文件', row)
            factor = QDoubleSpinBox()
            factor.setDecimals(6)
            factor.setRange(-1_000_000, 1_000_000)
            factor.setValue(1)
            factor.setSuffix(' nm/单位')
            factor.setAccessibleName(f'数据 {letter} 高度换算系数')
            factor.setToolTip('原文件为 nm 填 1；为 μm 填 1000。换算系数不能为 0。')
            factor.valueChanged.connect(self.inputs_changed)
            form.addRow('换算系数', factor)
            layout.addWidget(group)
            self.file_edits.append(edit)
            self.factors.append(factor)
            self.file_groups.append(group)
        self.load_button = QPushButton('导入并对比')
        self.load_button.setObjectName('PrimaryButton')
        self.load_button.setEnabled(False)
        layout.addWidget(self.load_button)
        self.status_label = QLabel('请选择数据 A 和数据 B。高度单位统一为 nm，横向坐标为像素。')
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.leveling = ComparisonLevelingControls()
        layout.addWidget(self.leveling)
        self.profile_group = QGroupBox('轮廓选择')
        self.profile_group.setObjectName('SurfaceControlGroup')
        form = QFormLayout(self.profile_group)
        self.profile_mode = QComboBox()
        self.profile_mode.addItems(['行轮廓', '列轮廓', '任意直线'])
        self.profile_mode.currentIndexChanged.connect(self.profile_changed)
        form.addRow('轮廓方向', self.profile_mode)
        self.profile_index = QSpinBox()
        self.profile_index.setRange(1, 1)
        self.profile_index.setKeyboardTracking(False)
        self.profile_index.setAccessibleName('轮廓行列序号，从 1 开始')
        self.profile_index.valueChanged.connect(self.profile_changed)
        form.addRow('行/列序号', self.profile_index)
        self.endpoints: list[QSpinBox] = []
        for name in ('起点 X', '起点 Y', '终点 X', '终点 Y'):
            spin = QSpinBox()
            spin.setRange(1, 1)
            spin.setKeyboardTracking(False)
            spin.setAccessibleName(f'轮廓{name}，从 1 开始')
            spin.valueChanged.connect(self.profile_changed)
            self.endpoints.append(spin)
            form.addRow(name, spin)
        self.select_line_button = QPushButton('在二维图上选择两点')
        form.addRow(self.select_line_button)
        self.export_button = QPushButton('导出轮廓数据（Origin）')
        self.export_button.setAccessibleName('导出两组轮廓数据供 Origin 绘图')
        self.export_button.setToolTip('导出图中 X/Y 像素坐标、A 高度、B 高度及 B−A 差值；支持 TXT 和 CSV。')
        self.export_button.setEnabled(False)
        form.addRow(self.export_button)
        self.profile_status = QLabel('序号与端点从 1 开始；两组数据使用相同像素路径。')
        self.profile_status.setWordWrap(True)
        form.addRow(self.profile_status)
        self.profile_group.setEnabled(False)
        layout.addWidget(self.profile_group)
        hint = QLabel('默认比较导入原值；可手动应用平面或三区调平。程序不自动配准，请先确认两组数据的横向标定及位置一致。')
        hint.setWordWrap(True)
        hint.setObjectName('MutedLabel')
        layout.addWidget(hint)
        layout.addStretch(1)

    def _choose_file(self, edit: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, '选择二维高度文本', edit.text(), 'Height Files (*.txt *.dat);;All Files (*)')
        if path:
            edit.setText(path)

    def ready(self) -> bool:
        return all(edit.text().strip() for edit in self.file_edits) and all(factor.value() != 0 for factor in self.factors)

    def paths(self) -> tuple[Path, Path]:
        return Path(self.file_edits[0].text().strip()), Path(self.file_edits[1].text().strip())

    def conversion_factors(self) -> tuple[float, float]:
        return self.factors[0].value(), self.factors[1].value()

    def configure_data(self, data: ComparisonData) -> None:
        rows, cols = data.common_shape
        with ExitStack() as stack:
            for spin, maximum, initial in zip(self.endpoints, (cols, rows, cols, rows), (1, 1, cols, rows), strict=True):
                stack.enter_context(QSignalBlocker(spin))
                spin.setRange(1, maximum)
                spin.setValue(initial)
        self.profile_group.setEnabled(True)

    def set_path(self, path: ProfilePath) -> None:
        with ExitStack() as stack:
            stack.enter_context(QSignalBlocker(self.profile_mode))
            self.profile_mode.setCurrentIndex(ProfileMode.LINE)
            for spin, value in zip(self.endpoints, (*path.start, *path.end), strict=True):
                stack.enter_context(QSignalBlocker(spin))
                spin.setValue(value + 1)
        self.profile_changed.emit()
