"""查看所选像素的干涉信号和同一次重建的扫描轨迹。"""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout

from app.reconstruction.bridge_config import BRIDGE_MODES


class BridgePixelWindow(QDialog):
    coordinates_changed = Signal(str, int, int)

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Tool)
        self.setAutoFillBackground(True)
        self.resize(950, 720)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.x_spin, self.y_spin = QSpinBox(), QSpinBox()
        self.layer = 'h_prime'
        for label, spin in (('像素 x', self.x_spin), ('像素 y', self.y_spin)):
            row.addWidget(QLabel(label)); row.addWidget(spin)
            spin.valueChanged.connect(self._coordinates_changed)
        row.addStretch()
        layout.addLayout(row)
        self.header_label = QLabel()
        self.header_label.setWordWrap(True)
        layout.addWidget(self.header_label)
        self.figure = Figure(constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(self.canvas)
        self.raw_axes, self.motion_axes, self.step_axes = self.figure.subplots(3, 1)

    def _coordinates_changed(self):
        self.coordinates_changed.emit(self.layer, self.x_spin.value(), self.y_spin.value())

    def update_model(self, cube, result, x, y, layer):
        self.layer = layer
        for spin, value, limit in ((self.x_spin,x,cube.shape[1]), (self.y_spin,y,cube.shape[0])):
            spin.blockSignals(True); spin.setRange(0,limit-1); spin.setValue(value); spin.blockSignals(False)
        details = result.extras
        name = BRIDGE_MODES[details['analysis_method']]
        self.setWindowTitle(f'{name} · 单像素与扫描轨迹')
        for ax in (self.raw_axes, self.motion_axes, self.step_axes):
            ax.clear()
        frames = np.arange(1, cube.shape[-1] + 1)
        self.raw_axes.plot(frames, cube[y, x], label='Intensity')
        self.raw_axes.set(xlabel='Frame number', ylabel='Intensity (counts)')
        self.raw_axes.legend()
        self.motion_axes.plot(frames, details['scan_positions_raw_um'], label='Nominal')
        self.motion_axes.plot(frames, details['scan_positions_used_um'], label='Estimated')
        self.motion_axes.set(xlabel='Frame number', ylabel='Position (μm)')
        self.motion_axes.legend()
        steps = details['scan_step_used_um']
        self.step_axes.plot(frames[1:], steps, label='Estimated')
        if "bridgev2_model_positions_um" in details:
            from app.plotting.bridge_panels import predicted_steps

            model = np.diff(details["bridgev2_model_positions_um"])
            for curve in predicted_steps(frames[1:], steps, model):
                self.step_axes.plot(curve.x, curve.y, linestyle="--", label="Predicted")
        self.step_axes.axhline(details["nominal_step_um"], color="gray", linestyle="--", label="Nominal")
        self.step_axes.set(xlabel='Frame number (later frame)', ylabel='Step size (μm)')
        self.step_axes.legend()
        height = result.h_prime[y, x]
        self.header_label.setText(f'{name}  ·  像素 ({x}, {y})  ·  高度 {height:.3f} nm  ·  {cube.shape[-1]} 帧')
        self.canvas.draw_idle()
