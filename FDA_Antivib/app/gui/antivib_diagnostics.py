"""Antivib 正式结果的原始计数及恢复轨迹；不再运行其他像素算法。"""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout

from app.reconstruction.bridge_config import BRIDGE_MODES


class AntivibPixelWindow(QDialog):
    coordinates_changed = Signal(str, int, int)

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Tool)
        self.setAutoFillBackground(True)
        self.resize(950, 720)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.x_spin, self.y_spin = QSpinBox(), QSpinBox()
        self.layer = 'h_prime'
        for label, spin in (('网格 x', self.x_spin), ('网格 y', self.y_spin)):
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
        is_sfv4 = details.get('analysis_method') == 'sfv4'
        is_bridge = details.get('analysis_method') in BRIDGE_MODES
        if is_bridge:
            name = BRIDGE_MODES[details['analysis_method']]
        else:
            name = 'SF-V4' if is_sfv4 else details['antivib_name']
        self.setWindowTitle(f'{name} · 单像素与扫描轨迹')
        for ax in (self.raw_axes, self.motion_axes, self.step_axes):
            ax.clear()
        frames = np.arange(1, cube.shape[-1] + 1)
        self.raw_axes.plot(frames, cube[y,x], label='原始计数')
        self.raw_axes.set(xlabel='帧号', ylabel='强度（计数）')
        self.raw_axes.legend()
        self.motion_axes.plot(frames, details['scan_positions_raw_um'], label='名义扫描位置')
        self.motion_axes.plot(frames, details['scan_positions_used_um'], label='恢复扫描位置')
        self.motion_axes.set(xlabel='帧号', ylabel='位置 / μm')
        self.motion_axes.legend()
        self.step_axes.plot(frames[1:], details['scan_step_used_um'], label='恢复步长')
        step_key = 'nominal_step_um' if is_sfv4 or is_bridge else 'antivib_nominal_step_um'
        self.step_axes.axhline(details[step_key], color='gray', linestyle='--', label='名义步长')
        self.step_axes.set(xlabel='帧号（步长对应后一帧）', ylabel='步长 / μm')
        self.step_axes.legend()
        stride = int(details.get('antivib_spatial_stride',1))
        height = result.h_prime[y,x]
        self.header_label.setText(f'{name} · 网格({x}, {y}) / 原图({x*stride}, {y*stride}) · '
            f'高度={height:.3f} nm · 完整{cube.shape[-1]}帧 · 空间采样间隔={stride}；'
            '轨迹为模型估计，无独立粗高度及像素相位输出。')
        if is_sfv4 or is_bridge:
            self.header_label.setText(f'{name}  ·  像素 ({x}, {y})  ·  高度 {height:.3f} nm  ·  {cube.shape[-1]} 帧')
        self.canvas.draw_idle()
