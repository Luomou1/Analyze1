"""累计扫描路线对比及 Origin 数据导出。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from app.core.scan_trajectory import ScanTrajectory, ScanTrajectoryError, export_scan_trajectory
from app.gui.mpl_canvas import TabFigureCanvas
from app.gui.mpl_font import configure_matplotlib_fonts
from app.reconstruction.bridge_config import BRIDGE_MODES, CENTROID


class ScanTrajectoryTab(QWidget):
    """只接收正式运行的坐标快照，当前参数面板不影响已有路线。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        configure_matplotlib_fonts()
        self.trajectory: ScanTrajectory | None = None
        self._selected: slice | None = None
        self.canvas = TabFigureCanvas(Figure(figsize=(10, 6), constrained_layout=True))
        self.axes = self.canvas.figure.add_subplot(111)
        self.export_button = QPushButton('导出累计扫描路线')
        self.export_button.setAccessibleName('导出图示范围内的帧号及名义和估计累计路径供 Origin 绘图')
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export)
        self.origin_button = QPushButton('导出 Origin 工程')
        self.origin_button.setEnabled(False)
        self.origin_button.setToolTip('保存可编辑的扫描路线和本轮重心版诊断图（.opju）')
        self.status = QLabel('完成重建后可查看扫描路线')
        self.method = 'gfda_1'
        self.status.setWordWrap(True)
        actions = QHBoxLayout()
        actions.addWidget(self.status, 1)
        actions.addWidget(self.origin_button)
        actions.addWidget(self.export_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas, 1)
        layout.addLayout(actions)

    def set_positions(self, nominal_um: NDArray[np.float64], estimated_um: NDArray[np.float64],
                      confidence: NDArray[np.float64], *, method: str = 'gfda_1') -> None:
        self.method = method
        self.trajectory = None
        self._selected = None
        self.export_button.setEnabled(False)
        self.origin_button.setEnabled(False)
        self.axes.clear()
        try:
            if method in BRIDGE_MODES:
                # 两条坐标共用同一扫描起点。缺少支持的曝光以 NaN 断线，导出也不补值。
                nominal = np.asarray(nominal_um, dtype=float)
                fitted = np.asarray(estimated_um, dtype=float)
                if (nominal.ndim != 1 or nominal.shape != fitted.shape or nominal.size < 2
                        or not np.isfinite(nominal).all() or np.isinf(fitted).any()):
                    raise ScanTrajectoryError(f'{BRIDGE_MODES[method]} 扫描坐标的维度或数值异常。')
                trajectory = ScanTrajectory((nominal-nominal[0])*1000, (fitted-nominal[0])*1000)
                segments = trajectory.estimated_segments(confidence)
                selected = slice(segments[0].start, segments[-1].stop)
            else:
                trajectory = ScanTrajectory.from_positions(nominal_um, estimated_um)
                selected = trajectory.observed_position_slice(confidence)
                segments = (selected,)
        except ScanTrajectoryError as error:
            self.axes.axis('off')
            self.axes.text(.5, .5, str(error), ha='center', va='center', transform=self.axes.transAxes)
            self.status.setText(str(error))
            self.canvas.draw_idle()
            return
        self.trajectory = trajectory
        self._selected = selected
        self.axes.axis('on')
        # 两条线共用原始帧号和相同区间，避免跨越无观测步长连线。
        frame_ids = np.arange(1, trajectory.nominal_nm.size+1)
        frames = frame_ids[selected]
        centroid = method == CENTROID
        titles = ('Nominal', 'Estimated') if centroid else ('名义扫描路线', '估计扫描路线')
        for i, segment in enumerate(segments):
            self.axes.plot(frame_ids[segment], trajectory.nominal_nm[segment], color='#0000ff',
                           linestyle='--', label=titles[0] if i == 0 else None)
            self.axes.plot(frame_ids[segment], trajectory.estimated_nm[segment], color='#ff0000',
                           linestyle='-', label=titles[1] if i == 0 else None)
        if centroid:
            for line in self.axes.lines:
                line.set_linewidth(2.)
        self.axes.set_title('名义与估计扫描路线')
        self.axes.set_xlabel('Frame')
        self.axes.set_ylabel('Position(nm)')
        if frames.size > 1:
            self.axes.set_xlim(frames[0], frames[-1])
        self.axes.grid(alpha=.2)
        self.axes.legend(loc='best')
        self.canvas.draw_idle()
        observed_frames = np.flatnonzero(np.asarray(confidence) > 0)+2
        if method in BRIDGE_MODES:
            self.status.setText(f'{BRIDGE_MODES[method]} · 第 {frames[0]}–{frames[-1]} 帧'
                                f' · {len(segments)} 段有效轨迹')
        elif method == 'sfv4':
            self.status.setText(f'SF-V4 · 有效参考区覆盖帧 {observed_frames[0]-1}–{observed_frames[-1]}'
                                f'  ·  显示帧 {frames[0]}–{frames[-1]}')
        else:
            self.status.setText(f'观测区间：{observed_frames[0]}～{observed_frames[-1]}帧；'
                                f'显示：{frames[0]}～{frames[-1]}帧，两端为名义步长。'
                                '纵轴为从扫描起点累计的位置；导出范围与图中一致，仅含帧号、名义累计路径和估计累计路径。')
        self.export_button.setEnabled(True)
        self.origin_button.setEnabled(True)

    def _export(self) -> None:
        if self.trajectory is None or self._selected is None:
            return
        filename, selected_filter = QFileDialog.getSaveFileName(
            self, '导出累计扫描路线', f'{self.method}_scan_trajectory.txt',
            'Tab-separated Text (*.txt);;CSV Files (*.csv)',
        )
        if not filename:
            return
        target = Path(filename)
        if not target.suffix:
            target = target.with_suffix('.csv' if selected_filter.startswith('CSV') else '.txt')
        try:
            export_scan_trajectory(target, self.trajectory, self._selected)
        except (OSError, ValueError) as error:
            self.status.setText(f'导出失败：{error}')
        else:
            start, stop, _ = self._selected.indices(self.trajectory.nominal_nm.size)
            self.status.setText(f'已导出第{start+1}～{stop}帧（共{stop-start}帧）：{target}；'
                                '仅含3列：帧号、名义累计路径、估计累计路径（nm）。')
