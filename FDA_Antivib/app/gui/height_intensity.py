"""结果预览中的GFDA相邻帧高度—强度映射及Origin表格导出。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget

from app.core.result_model import AnalysisResult
from app.gui.mpl_font import configure_matplotlib_fonts
from app.reconstruction.gfda_pair_diagnostics import HeightIntensityPair, HeightIntensitySource, export_height_intensity
from app.reconstruction.gfda_phase import GfdaError
from app.reconstruction.spectrum import FloatArray


class HeightIntensityTab(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        configure_matplotlib_fonts()
        self.source: HeightIntensitySource | None = None
        self.pair_result: HeightIntensityPair | None = None
        self.first_frame = QSpinBox(self)
        self.first_frame.setAccessibleName('高度—强度相邻帧对的第一帧')
        self.first_frame.setKeyboardTracking(False)
        self.first_frame.valueChanged.connect(self._refresh)
        self.pair_label = QLabel('相邻帧对')
        self.export_button = QPushButton('导出绘图数据（Origin）')
        self.export_button.clicked.connect(self._export)
        self.export_button.setEnabled(False)
        actions = QHBoxLayout()
        actions.addWidget(QLabel('第一帧'))
        actions.addWidget(self.first_frame)
        actions.addWidget(self.pair_label)
        actions.addStretch(1)
        actions.addWidget(self.export_button)
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(10, 6), constrained_layout=True))
        self.axes = self.canvas.figure.add_subplot(111)
        self.status = QLabel('正式GFDA-1分析完成后可选择相邻帧对。')
        self.status.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(actions)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.status)

    def set_result(self, cube: FloatArray | None, result: AnalysisResult) -> None:
        self.source = None
        self.pair_result = None
        self.export_button.setEnabled(False)
        self.axes.clear()
        self.first_frame.setEnabled(False)
        self.pair_label.setText('相邻帧对')
        if cube is None:
            self.status.setText('缺少本次分析的原始图像，请重新执行GFDA-1分析。')
            self.canvas.draw_idle()
            return
        try:
            self.source = HeightIntensitySource.from_result(cube, result.extras)
        except GfdaError as error:
            self.status.setText(str(error))
            self.canvas.draw_idle()
            return
        self.first_frame.blockSignals(True)
        self.first_frame.setRange(1, cube.shape[-1]-1)
        self.first_frame.setValue(sum(self.source.reference_range)//2+1)
        self.first_frame.blockSignals(False)
        self.first_frame.setEnabled(True)
        self._refresh()

    def _refresh(self) -> None:
        self.pair_result = None
        self.export_button.setEnabled(False)
        self.axes.clear()
        if self.source is None:
            return
        self.pair_label.setText(f'第{self.first_frame.value()}帧 / 第{self.first_frame.value()+1}帧')
        try:
            pair = self.source.pair(self.first_frame.value())
        except GfdaError as error:
            self.status.setText(str(error))
            self.canvas.draw_idle()
            return
        self.pair_result = pair
        self.pair_label.setText(f'第{pair.first_frame}帧 / 第{pair.first_frame+1}帧')
        grid = np.linspace(pair.height_um.min(), pair.height_um.max(), 513)
        curves = pair.curve(grid)
        for column, color, fit_color, marker in (
                (0, '#2463a7', '#111111', 'o'), (1, '#c44931', '#400060', 'x')):
            label = f'第{pair.first_frame+column}帧'
            self.axes.scatter(pair.height_um*1000, pair.normalized[:, column], s=7,
                alpha=.35, color=color, marker=marker, zorder=1, label=label+'参考像素')
            self.axes.plot(grid*1000, curves[:, column], color=fit_color, linewidth=1.5,
                linestyle='-' if column == 0 else '--', zorder=3,
                label=label+'七参数拟合')
        self.axes.set_title('高度—强度')
        self.axes.set_xlabel('Reference height (nm)')
        self.axes.set_ylabel('Intensity')
        self.axes.grid(alpha=.2)
        self.axes.legend(loc='best')
        motion = (f'正式观测步长{pair.observed_step_nm:.4f} nm'
                  if np.isfinite(pair.observed_step_nm) else '本次未观测该帧对，曲线仅供查看')
        self.status.setText(f'默认参考组：{pair.height_um.size}个像素；组中心{pair.group_center_um*1000:.3f} nm；'
                            f'{motion}。导出仅含5列：高度X、两帧强度Y、两条拟合线Y。')
        self.export_button.setEnabled(True)
        self.canvas.draw_idle()

    def _export(self) -> None:
        if self.pair_result is None:
            return
        pair = self.pair_result
        filename, selected_filter = QFileDialog.getSaveFileName(self, '导出高度—强度绘图数据',
            f'gfda_pair_{pair.first_frame}_{pair.first_frame+1}.csv',
            'CSV Files (*.csv);;Tab-separated Text (*.txt)')
        if not filename:
            return
        target = Path(filename)
        if not target.suffix:
            target = target.with_suffix('.txt' if selected_filter.startswith('Tab') else '.csv')
        try:
            export_height_intensity(target, pair)
        except (OSError, ValueError) as error:
            self.status.setText(f'导出失败：{error}')
        else:
            self.status.setText(f'已导出第{pair.first_frame}/{pair.first_frame+1}帧的5列绘图数据：{target}')
