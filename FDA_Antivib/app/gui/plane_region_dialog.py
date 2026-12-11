"""单个平面区域的二维、三维与测量指标窗口。"""
from typing import Final

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QShowEvent
from PySide6.QtWidgets import QDialog, QHBoxLayout, QPlainTextEdit, QPushButton, QSplitter, QVBoxLayout, QWidget

from app.core.plane_regions import PlaneRegion

_PREFERRED_WINDOW_SIZE: Final = QSize(1580, 920)
_MINIMUM_WINDOW_SIZE: Final = QSize(1100, 640)
_SCREEN_INSET: Final = 32


class PlaneRegionDialog(QDialog):
    """关闭窗口释放三维资源，区域快照由列表继续保留。"""

    def __init__(self, region: PlaneRegion, number: int, parent: QWidget) -> None:
        super().__init__(parent)
        # 复用现有画布，局部导入避免主页面与区域控件的导入循环。
        from app.gui.surface_analysis_page import ResultFigureCanvas, Surface3DCanvas, _build_canvas_tab

        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.setSizeGripEnabled(True)
        self._initial_view_fitted = False
        self.height_canvas = ResultFigureCanvas()
        self.surface_canvas = Surface3DCanvas()
        self.height_canvas.setMinimumWidth(260)
        self.surface_canvas.setMinimumWidth(300)
        self.height_canvas.draw_height_map(region.data, '区域二维高度图（局部像素坐标）')
        self.surface_canvas.draw_surface(region.data, 'Region 3D surface')
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(_build_canvas_tab(self.height_canvas))
        splitter.addWidget(self.surface_canvas)
        splitter.setChildrenCollapsible(False)
        self.metrics = QPlainTextEdit()
        self.metrics.setReadOnly(True)
        self.metrics.setMinimumWidth(260)
        self.metrics.setAccessibleName('区域测量指标')
        left, top, right, bottom = region.bounds
        values = region.data[np.isfinite(region.data)]
        self.metrics.setPlainText('\n'.join((
            f'Sa：{region.sa:.6f} nm', f'Sq：{region.sq:.6f} nm', f'PV：{region.pv:.6f} nm', '',
            '区域实际高度（nm）：',
            f'最低：{values.min():.6f}', f'最高：{values.max():.6f}', f'平均：{values.mean():.6f}', '',
            f'有效点：{region.valid_count}（{region.valid_ratio:.2%}）',
            f'区域尺寸：{right - left} × {bottom - top} 像素',
            '全图范围（从 0 开始）：', f'X：{left}–{right - 1}', f'Y：{top}–{bottom - 1}', '',
            '数据：当前处理后表面的裁剪。',
            '高度与主图相同；未额外减均值或重新调平。', '',
            'Sa = mean(|z|)', 'Sq = sqrt(mean(z²))',
            'z 为区域有效点的处理后高度。',
            '零基准由主页面去形状设置决定，可能不同于输入文件的原始高度。',
        )))
        splitter.addWidget(self.metrics)
        # 三个面板全部加入后再分配宽度，图像随窗口扩展，指标保留可读宽度。
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([560, 560, 300])
        layout = QVBoxLayout(self)
        layout.addWidget(splitter, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        close_button = QPushButton('关闭')
        close_button.clicked.connect(self.close)
        row.addWidget(close_button)
        layout.addLayout(row)
        # 使用 Qt 的逻辑像素适配当前屏幕与 DPI，并给窗口边框和任务栏留空间。
        available = self.screen().availableGeometry().size() - QSize(2 * _SCREEN_INSET, 2 * _SCREEN_INSET)
        self.setMinimumSize(_MINIMUM_WINDOW_SIZE.boundedTo(available))
        self.resize(_PREFERRED_WINDOW_SIZE.boundedTo(available))
        self.rename(number)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if not self._initial_view_fitted:
            self._initial_view_fitted = True
            # VTK 首次建图时窗口尚未布局；等视口获得真实尺寸后再适配相机。
            QTimer.singleShot(0, self.surface_canvas.reset_view)

    def rename(self, number: int) -> None:
        self.setWindowTitle(f'区域{number} 分析')

    def done(self, result: int) -> None:
        # Esc 使用 reject/done；窗口关闭按钮使用 closeEvent，两条路径均须释放 VTK。
        self.surface_canvas.shutdown()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.surface_canvas.shutdown()
        super().closeEvent(event)
