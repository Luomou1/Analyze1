"""LG-JPR的原始计数模型与公共光学相位，只使用本次正式结果。"""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSpinBox, QVBoxLayout, QWidget

from app.core.result_model import AnalysisResult


class JprPixelWindow(QWidget):
    """可切换坐标的诊断窗口，保留当前结果及坐标控件状态。"""

    coordinates_changed = Signal(str, int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Tool)
        self.setWindowTitle('LG-JPR v0.2 · 单像素模型')
        self.resize(950, 720)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.x_spin = QSpinBox()
        self.y_spin = QSpinBox()
        self.layer = 'h_prime'
        for label, spin in (('x', self.x_spin), ('y', self.y_spin)):
            row.addWidget(QLabel(label))
            row.addWidget(spin)
            spin.valueChanged.connect(self._coordinates_changed)
        row.addStretch()
        layout.addLayout(row)
        self.header_label = QLabel()
        self.header_label.setWordWrap(True)
        layout.addWidget(self.header_label)
        self.figure = Figure(constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas)
        self.raw_axes, self.phase_axes = self.figure.subplots(2, 1)

    def _coordinates_changed(self) -> None:
        self.coordinates_changed.emit(self.layer, self.x_spin.value(), self.y_spin.value())

    def update_model(self, cube: np.ndarray, result: AnalysisResult,
                     x: int, y: int, layer: str) -> None:
        """复现原Metro诊断的计数模型，公共相位不转换为机械位移。"""
        self.layer = layer
        for spin, value, limit in ((self.x_spin, x, cube.shape[1]), (self.y_spin, y, cube.shape[0])):
            spin.blockSignals(True)
            spin.setRange(0, limit - 1)
            spin.setValue(value)
            spin.blockSignals(False)
        diag = result.extras
        raw = np.asarray(cube[y, x], dtype=float)
        frames = np.arange(len(raw))
        z = frames * float(diag['jpr_nominal_step_um'])
        phase = np.asarray(diag['jpr_common_phase_rad'])
        self.raw_axes.clear()
        self.phase_axes.clear()
        self.raw_axes.plot(frames, raw, label='原始解码计数')
        if np.isfinite(result.h_prime[y, x]):
            height = float(result.h_prime[y, x]) / 1000 - float(diag['jpr_start_um'])
            d = z - height
            angle = float(diag['jpr_carrier_rad_per_um']) * (d + float(diag['jpr_gauge_um'])) + phase
            for k, coefficient in enumerate(np.asarray(diag['jpr_source_coefficients'])):
                angle += coefficient * np.clip(d / 3, -1, 1) ** (k + 1)
            template = np.exp(-.5 * (d / float(diag['jpr_width_um'])) ** 2) * np.cos(angle)
            design = np.column_stack([np.ones(len(z)), np.linspace(-1, 1, len(z)), template])
            fitted = design @ np.linalg.lstsq(design, raw, rcond=None)[0]
            self.raw_axes.plot(frames, fitted, label='LG-JPR最终计数模型')
        self.raw_axes.set(xlabel='实际扫描帧（从0计）', ylabel='counts')
        self.raw_axes.legend()
        self.phase_axes.plot(frames, phase)
        self.phase_axes.set(xlabel='实际扫描帧（从0计）', ylabel='公共相位 / rad')
        self.header_label.setText(
            f'LG-JPR v0.2 · ({x}, {y}) · 完整{len(raw)}帧 · 公共相位含光学及模型误差，不等同于机械位移。')
        self.canvas.draw_idle()
