"""分别为两组对比数据框选三区，取消时不改变当前结果。"""
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPushButton, QVBoxLayout, QWidget

from app.core.comparison_leveling import RegionPair, RegionSelection
from app.core.height_comparison import ComparisonData, HeightMatrix


class ComparisonRegionDialog(QDialog):
    def __init__(self, matrix: HeightMatrix, title: str, parent: QWidget) -> None:
        super().__init__(parent)
        # 使用台阶分析现有的三区交互，保持区域边界与数值算法一致。
        from app.gui.surface_analysis_page import StepSelectionCanvas

        self.setWindowTitle(title)
        self.resize(900, 650)
        self._matrix = matrix
        layout = QVBoxLayout(self)
        label = QLabel(f'{title}\n请依次拖动框选同层参考区 A、B 和测量区 C；三个区域不能重叠。')
        label.setWordWrap(True)
        layout.addWidget(label)
        self.canvas = StepSelectionCanvas()
        layout.addWidget(self.canvas, 1)
        self.reset_button = QPushButton('重新框选')
        self.reset_button.clicked.connect(self._reset)
        layout.addWidget(self.reset_button)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('确认三区')
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.canvas.regions_changed.connect(self._regions_changed)
        self._reset()

    def _reset(self) -> None:
        self.canvas.start_region_selection(self._matrix, three_regions=True)

    def _regions_changed(self, regions: RegionSelection) -> None:
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(len(regions) == 3)

    def done(self, result: int) -> None:
        self.canvas.shutdown()
        super().done(result)


def select_comparison_regions(data: ComparisonData, parent: QWidget) -> RegionPair | None:
    selections: list[RegionSelection] = []
    for letter, name, matrix in zip(('A', 'B'), data.names, (data.first, data.second), strict=True):
        dialog = ComparisonRegionDialog(matrix, f'数据 {letter}：{name} — 三区调平', parent)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            selections.append(dialog.canvas.regions)
        finally:
            dialog.deleteLater()
    return selections[0], selections[1]
