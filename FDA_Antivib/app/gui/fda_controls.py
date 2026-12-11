"""普通FDA参数独立保存，切换工作流不会覆盖High/High1G设置。"""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QFormLayout, QLabel, QSpinBox, QWidget

from app.reconstruction.fda_config import FdaConfig


class FdaControls(QWidget):
    """FDA专用参数面板；配置快照不可变，并参与公共载频缓存签名。"""
    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        form = QFormLayout(self)
        form.addRow(QLabel('普通FDA参数', self))
        self.modulation = QDoubleSpinBox(); self.modulation.setRange(0, 100); self.modulation.setValue(7)
        self.modulation.setSuffix(' %')
        self.modulation.setToolTip('频谱功率门限使用相机满量程与最低调制度。')
        form.addRow('最低调制度', self.modulation)
        self.orders = QComboBox()
        for label, value in [('参考位置', -1), ('公共相偏对齐', 1), ('空间模型校正', 2),
                             ('平面趋势校正', 3), ('相位区域连接', 4), ('参考位置加模型', 5)]:
            self.orders.addItem(label, value)
        self.orders.setCurrentIndex(self.orders.findData(2))
        form.addRow('级次处理', self.orders)
        self.prefilter = QComboBox()
        for label, value in [('关闭', -1), ('3×3', 0), ('5×5', 1), ('7×7', 2)]:
            self.prefilter.addItem(label, value)
        self.prefilter.setCurrentIndex(self.prefilter.findData(0))
        form.addRow('参考位置预滤波', self.prefilter)
        self.gap_threshold = QDoubleSpinBox(); self.gap_threshold.setRange(.01, 100); self.gap_threshold.setValue(10)
        self.gap_threshold.setSuffix(' %'); form.addRow('差值连接门限', self.gap_threshold)
        self.phase_threshold = QDoubleSpinBox(); self.phase_threshold.setRange(.01, 100); self.phase_threshold.setValue(10)
        self.phase_threshold.setSuffix(' %'); form.addRow('相位连接门限', self.phase_threshold)
        self.connection = QComboBox(); self.connection.addItem('抗噪连接', 0); self.connection.addItem('简单连接', 1)
        form.addRow('区域连接方式', self.connection)
        self.minimum_region = QSpinBox(); self.minimum_region.setRange(1, 2147483647)
        self.minimum_region.setValue(1); form.addRow('最小区域像素数', self.minimum_region)
        self.direction = QComboBox(); self.direction.addItem('正向', 1); self.direction.addItem('反向', -1)
        form.addRow('扫描方向', self.direction)
        self.frequency = QComboBox(); self.frequency.addItem('自动（原厂默认）', 0); self.frequency.addItem('宽频段', 1)
        self.frequency.setToolTip('64点时可切换频段，其他长度按原厂使用全部有效正频段。')
        form.addRow('分析频段', self.frequency)
        for spin in (self.modulation, self.gap_threshold, self.phase_threshold, self.minimum_region):
            spin.valueChanged.connect(self._changed)
        for combo in (self.orders, self.prefilter, self.connection, self.direction, self.frequency):
            combo.currentIndexChanged.connect(self._changed)
        self._update_enabled()
        self.setVisible(False)

    def _changed(self) -> None:
        self._update_enabled(); self.changed.emit()

    def _update_enabled(self) -> None:
        mode = self.orders.currentData()
        self.prefilter.setEnabled(mode in (1, 2, 3, 5))
        self.gap_threshold.setEnabled(mode in (2, 3, 5))
        self.connection.setEnabled(mode == 4)
        self.phase_threshold.setEnabled(mode == 4 and self.connection.currentData() == 0)
        self.minimum_region.setEnabled(mode == 4)

    def config(self) -> FdaConfig:
        return FdaConfig(minimum_modulation=self.modulation.value(), fringe_mode=int(self.orders.currentData()),
            prefilter=int(self.prefilter.currentData()), gap_threshold_percent=self.gap_threshold.value(),
            phase_threshold_percent=self.phase_threshold.value(), connection_type=int(self.connection.currentData()),
            minimum_region_size=self.minimum_region.value(), scan_direction=int(self.direction.currentData()),
            frequency_mode=int(self.frequency.currentData()))
