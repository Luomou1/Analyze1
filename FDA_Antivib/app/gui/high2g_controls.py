"""High2G-new的Metro参数面板；与64点手动频带设置分别保存。"""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QLabel, QSpinBox, QWidget
from app.reconstruction.high2g_new_config import High2GNewConfig, WindowPolicy, BandPolicy


class High2GNewControls(QWidget):
    changed = Signal()

    def __init__(self, parent: QWidget | None = None, *, title: str = 'High2G-new · Metro前端') -> None:
        super().__init__(parent)
        form = QFormLayout(self)
        form.addRow(QLabel(title, self))
        self.window = QComboBox()
        for label, value in [('按步长 · 4.56 μm', WindowPolicy.ADAPTIVE), ('固定64帧', WindowPolicy.FIXED64),
                             ('自定义帧数', WindowPolicy.MANUAL), ('完整扫描', WindowPolicy.FULL)]:
            self.window.addItem(label, value)
        form.addRow('窗口策略', self.window)
        self.length = QSpinBox(); self.length.setRange(10, 100000); self.length.setValue(92)
        form.addRow('自定义帧数', self.length)
        self.band = QComboBox()
        for label, value in [('窄带 · bin13～20', BandPolicy.NARROW), ('全部正频率', BandPolicy.WIDE),
                             ('手动搜索范围', BandPolicy.MANUAL)]:
            self.band.addItem(label, value)
        form.addRow('搜索频带', self.band)
        self.bin_low = QSpinBox(); self.bin_low.setRange(1, 49998); self.bin_low.setValue(13)
        self.bin_high = QSpinBox(); self.bin_high.setRange(3, 50000); self.bin_high.setValue(20)
        form.addRow('最低bin', self.bin_low); form.addRow('最高bin', self.bin_high)
        self.modulation = QDoubleSpinBox(); self.modulation.setRange(0, 100); self.modulation.setValue(7)
        self.modulation.setSuffix(' %'); form.addRow('最小调制度', self.modulation)
        self.gain = QDoubleSpinBox(); self.gain.setDecimals(4); self.gain.setRange(.001, 65536); self.gain.setValue(1)
        self.gain.setToolTip('原厂FFT输入强度 / 当前解码强度；功率门限除以倍率平方。')
        form.addRow('输入强度倍率', self.gain)
        self.quantize = QCheckBox('差分按8/32强度量化'); self.quantize.setChecked(False)
        form.addRow(self.quantize)
        note = QLabel('连续P>T频带，至少3点；实际使用左边界起最多8点。窗口不足无效。')
        note.setWordWrap(True); form.addRow(note)
        for combo in (self.window, self.band):
            combo.currentIndexChanged.connect(self._changed)
        for spin in (self.length, self.bin_low, self.bin_high, self.modulation, self.gain):
            spin.valueChanged.connect(self._changed)
        self.quantize.toggled.connect(self._changed)
        self._update_enabled()
        self.hide()

    def _update_enabled(self) -> None:
        self.length.setEnabled(self.window.currentData() == WindowPolicy.MANUAL)
        manual = self.band.currentData() == BandPolicy.MANUAL
        self.bin_low.setEnabled(manual); self.bin_high.setEnabled(manual)

    def _changed(self) -> None:
        # 调整上下限时保持至少3个候选点，避免一次编辑的中间状态污染缓存签名。
        if self.bin_high.value()-self.bin_low.value() < 2:
            if self.sender() == self.bin_high:
                self.bin_low.blockSignals(True)
                self.bin_low.setValue(self.bin_high.value()-2)
                self.bin_low.blockSignals(False)
            else:
                self.bin_high.blockSignals(True)
                self.bin_high.setValue(self.bin_low.value()+2)
                self.bin_high.blockSignals(False)
        self._update_enabled(); self.changed.emit()

    def config(self) -> High2GNewConfig:
        return High2GNewConfig(window_policy=WindowPolicy(self.window.currentData()), manual_window=self.length.value(),
            band_policy=BandPolicy(self.band.currentData()), bin_low=self.bin_low.value(), bin_high=self.bin_high.value(),
            modulation_percent=self.modulation.value(), native_gain=self.gain.value(), quantize_peak=self.quantize.isChecked())
