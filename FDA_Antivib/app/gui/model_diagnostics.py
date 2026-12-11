"""模型诊断仅查看正式结果快照，不用普通 FDA 重算模型相位。"""
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFormLayout, QLabel, QSpinBox, QVBoxLayout, QWidget

from app.core.result_model import AnalysisResult
from app.gui.mpl_font import configure_matplotlib_fonts


class ModelMotionWindow(QWidget):
    def __init__(self, result: AnalysisResult, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.Tool)
        self.setWindowTitle(f"{result.extras['analysis_method']} 扫描轨迹")
        self.resize(880, 650)
        layout = QVBoxLayout(self)
        figure = Figure(constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(figure)
        layout.addWidget(self.canvas)
        position, step, confidence = figure.subplots(3, 1, sharex=True)
        font = configure_matplotlib_fonts()
        nominal = np.asarray(result.extras['scan_positions_raw_um'])
        used = np.asarray(result.extras['scan_positions_used_um'])
        frames = np.arange(len(nominal))+1
        position.plot(frames, (used-nominal)*1000)
        position.set_ylabel('坐标修正 (nm)', fontproperties=font)
        step.plot(frames[1:], np.diff(used)*1000)
        step.set_ylabel('实际步进 (nm)', fontproperties=font)
        # ModelFit 的置信量按帧保存，共 M 项；GFDA 的 M−1 步进置信量不混入。
        confidence.plot(frames, np.asarray(result.extras['scan_step_confidence']))
        confidence.set_ylabel('帧置信量', fontproperties=font)
        confidence.set_xlabel('帧号（1起）', fontproperties=font)


class ModelPixelWindow(QWidget):
    coordinates_changed = Signal(str, int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.Tool)
        self.resize(900, 600)
        self._layer = 'h_prime'
        layout = QVBoxLayout(self)
        coordinates = QFormLayout()
        self.x_coordinate = QSpinBox(self); self.y_coordinate = QSpinBox(self)
        coordinates.addRow('X', self.x_coordinate); coordinates.addRow('Y', self.y_coordinate)
        layout.addLayout(coordinates)
        for spin in (self.x_coordinate, self.y_coordinate):
            spin.valueChanged.connect(self._request_coordinates)
        self.summary = QLabel(self)
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        figure = Figure(constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(figure)
        self.raw_axes, self.position_axes = figure.subplots(2, 1)
        layout.addWidget(self.canvas)

    def _request_coordinates(self, _value: int) -> None:
        self.coordinates_changed.emit(self._layer, self.x_coordinate.value(), self.y_coordinate.value())

    def update_model(self, cube: np.ndarray, result: AnalysisResult, x: int, y: int, layer: str) -> None:
        self._layer = layer
        for spin, size, value in ((self.x_coordinate, cube.shape[1], x), (self.y_coordinate, cube.shape[0], y)):
            spin.blockSignals(True)
            spin.setRange(0, size-1); spin.setValue(value)
            spin.blockSignals(False)
        self.setWindowTitle(f"{result.extras['analysis_method']} 像素诊断")
        phase = np.asarray(result.extras['model_phase_rad'])[y, x]
        residual = np.asarray(result.extras['model_residual'])[y, x]
        self.summary.setText(f'x={x}, y={y}；模型粗高度 {result.h[y,x]:.6f} nm；'
            f'最终高度 {result.h_prime[y,x]:.6f} nm；模型相位 {phase:.6f} rad；'
            f'强度拟合残差 {residual:.6g}。相位为模型拟合参数，绝对高度原点尚未认证。')
        nominal = np.asarray(result.extras['scan_positions_raw_um'])
        used = np.asarray(result.extras['scan_positions_used_um'])
        frames = np.arange(len(nominal))+1
        font = configure_matplotlib_fonts()
        self.raw_axes.clear()
        self.raw_axes.plot(frames, cube[y, x])
        self.raw_axes.set_title('完整原始强度序列', fontproperties=font)
        self.raw_axes.set_xlabel('帧号（1起）', fontproperties=font)
        self.raw_axes.set_ylabel('强度', fontproperties=font)
        self.position_axes.clear()
        self.position_axes.plot(frames, (used-nominal)*1000)
        self.position_axes.set_ylabel('公共坐标修正 (nm)', fontproperties=font)
        self.position_axes.set_xlabel('帧号（1起）', fontproperties=font)
        self.canvas.draw_idle()
