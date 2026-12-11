"""GFDA-1 的初始前端、非均匀频谱范围和独立最终拟合器选择。"""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QFormLayout, QLabel, QWidget

from app.reconstruction.gfda_1_config import (
    BOUNDARY_FRAME_OPTIONS, DEFAULT_BOUNDARY_FRAMES,
    Gfda1Config, Gfda1FitMode, Gfda1Frontend, Gfda1SpectrumMode,
)


class Gfda1Controls(QWidget):
    """每次读取均生成独立的不可变配置，供正式分析和公共载频预览共用。"""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._step_um = .05
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.frontend = QComboBox(self)
        self.frontend.setAccessibleName('GFDA-1 初始前端')
        self.frontend.addItem('High2G-new', Gfda1Frontend.HIGH2G_NEW)
        self.frontend.addItem('High2G', Gfda1Frontend.HIGH2G)
        form.addRow('初始前端', self.frontend)
        self.spectrum_mode = QComboBox(self)
        self.spectrum_mode.setAccessibleName('GFDA-1 非均匀频谱范围')
        self.spectrum_mode.addItem('逐像素寻峰后的连续局部窗口', Gfda1SpectrumMode.LOCAL)
        self.spectrum_mode.addItem('完整扫描帧数 · 仅拟合载频有效带', Gfda1SpectrumMode.FULL)
        form.addRow('非均匀频谱范围', self.spectrum_mode)
        self.boundary_frames = QComboBox(self)
        self.boundary_frames.setAccessibleName('GFDA-1 参考组偏移')
        for frames in BOUNDARY_FRAME_OPTIONS:
            self.boundary_frames.addItem(f'±{frames} 帧对', frames)
        self.boundary_frames.setToolTip('92帧局部窗口中，中央可靠区前后最多估计的帧对数；默认10。')
        form.addRow('参考组偏移', self.boundary_frames)
        self.fit_mode = QComboBox(self)
        self.fit_mode.setAccessibleName('GFDA-1 最终相位拟合')
        self.fit_mode.addItem('Metro · 主峰附近拟合', Gfda1FitMode.PEAK)
        self.fit_mode.addItem('High2G-new · 左端最多8点', Gfda1FitMode.HIGH2G_NEW)
        form.addRow('最终相位拟合', self.fit_mode)
        note = QLabel('局部窗口：High2G 为 64 帧；High2G-new 按 4.56 μm / 名义步长向上取整'
                      '（0.05 μm 时为 92 帧）。窗口不足的像素无效。校正表按本次扫描自动生成。'
                      '92帧局部窗口可选偏移10/20/30，默认10；恢复坐标不平滑。', self)
        note.setWordWrap(True)
        form.addRow(note)
        self.frontend.currentIndexChanged.connect(self._options_changed)
        self.spectrum_mode.currentIndexChanged.connect(self._options_changed)
        self.boundary_frames.currentIndexChanged.connect(lambda _index: self.changed.emit())
        self.fit_mode.currentIndexChanged.connect(lambda _index: self.changed.emit())
        self.hide()

    def set_step(self, step_um: float) -> None:
        self._step_um = step_um
        self._options_changed()

    def _options_changed(self) -> None:
        config = Gfda1Config(frontend=Gfda1Frontend(self.frontend.currentData()),
                            spectrum_mode=Gfda1SpectrumMode(self.spectrum_mode.currentData()))
        self.boundary_frames.setEnabled(config.supports_boundary_selection(self._step_um, 0))
        self.changed.emit()

    def config(self) -> Gfda1Config:
        return Gfda1Config(frontend=Gfda1Frontend(self.frontend.currentData()),
                           spectrum_mode=Gfda1SpectrumMode(self.spectrum_mode.currentData()),
                           fit_mode=Gfda1FitMode(self.fit_mode.currentData()),
                           boundary_frames=int(self.boundary_frames.currentData())
                           if self.boundary_frames.isEnabled() else DEFAULT_BOUNDARY_FRAMES)
