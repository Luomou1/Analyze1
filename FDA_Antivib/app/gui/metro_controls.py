"""GFDA-Metro 最小调制度设置。"""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDoubleSpinBox, QFormLayout, QLabel, QVBoxLayout, QWidget

from app.reconstruction.high2g_new_config import High2GNewConfig
from app.reconstruction.metro_options import MetroOptions


class MetroControls(QWidget):
    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.modulation_form = QWidget(self)
        form = QFormLayout(self.modulation_form)
        self.modulation = QDoubleSpinBox(self)
        self.modulation.setRange(0, 100)
        self.modulation.setValue(7.)
        self.modulation.setSuffix(' %')
        self.modulation.setAccessibleName('Metro 最小调制度')
        self.modulation.valueChanged.connect(lambda _value: self.changed.emit())
        form.addRow('最小调制度', self.modulation)
        layout.addWidget(self.modulation_form)
        self.note = QLabel('GFDA-Metro：局部窗口自动公共K0，完整帧非均匀重建，保留恢复坐标。', self)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.hide()

    def options(self) -> MetroOptions:
        return MetroOptions(frontend=High2GNewConfig(modulation_percent=self.modulation.value()))
