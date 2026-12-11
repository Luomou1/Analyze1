"""平面分析任意数量区域的创建、列表与窗口管理。"""
from functools import partial
from typing import TYPE_CHECKING, Callable

import numpy as np
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from app.core.plane_regions import PlaneRegion, analyze_region
from app.core.surface_options import SurfaceAnalysisError
from app.gui.plane_region_dialog import PlaneRegionDialog
from app.gui.plane_region_selection import PlaneRegionSelection
from app.gui.widgets import SectionHeader

if TYPE_CHECKING:
    from app.gui.surface_analysis_page import ResultFigureCanvas


class PlaneRegionPanel(QWidget):
    """列表顺序决定显示编号；数据与弹窗按区域对象关联。"""

    def __init__(self, canvas: 'ResultFigureCanvas', activate_map: Callable[[], None]) -> None:
        super().__init__()
        self._data: np.ndarray | None = None
        self._active: PlaneRegion | None = None
        self._activate_map = activate_map
        self.regions: list[PlaneRegion] = []
        self.dialogs: dict[PlaneRegion, PlaneRegionDialog] = {}
        self.view_buttons: list[QPushButton] = []
        self.delete_buttons: list[QPushButton] = []
        self.selection = PlaneRegionSelection(canvas)
        self.selection.changed.connect(self._selection_changed)
        self.selection.cancelled.connect(self._cancel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(SectionHeader('区域分析', '在二维高度图中框选，可添加任意数量的矩形区域。'))
        self.add_button = QPushButton('新增区域')
        self.add_button.setAccessibleName('新增矩形分析区域')
        self.add_button.clicked.connect(self._begin)
        layout.addWidget(self.add_button)
        self._pending_controls = QWidget()
        pending = QHBoxLayout(self._pending_controls)
        pending.setContentsMargins(0, 0, 0, 0)
        self.confirm_button = QPushButton('确认区域')
        self.confirm_button.clicked.connect(self._confirm)
        self.cancel_button = QPushButton('取消')
        self.cancel_button.clicked.connect(self._cancel)
        pending.addWidget(self.confirm_button)
        pending.addWidget(self.cancel_button)
        layout.addWidget(self._pending_controls)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self._rows = QVBoxLayout()
        self._rows.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self._rows)
        self.set_source(None)

    def set_source(self, data: np.ndarray | None) -> None:
        """输入/处理结果变化先关闭全部旧窗口，不能把旧区域移植到新矩阵。"""
        for dialog in tuple(self.dialogs.values()):
            dialog.close()
        self.dialogs.clear()
        self.regions.clear()
        self._active = None
        self._data = data
        self.selection.clear()
        self._cancel()
        self._rebuild_rows()
        self.hint.setText('暂无区域，点击“新增区域”开始框选。' if data is not None else '平面分析完成后可选择区域。')

    def _begin(self) -> None:
        if self._data is None:
            return
        self._activate_map()
        self.selection.begin(self._data.shape)
        self.add_button.setEnabled(False)
        self._pending_controls.show()
        self.confirm_button.setEnabled(False)
        self.hint.setText('拖出矩形，可调整边界；点击“确认区域”保存，或取消本次框选。')

    def _selection_changed(self, ready: bool, message: str) -> None:
        self.confirm_button.setEnabled(ready)
        self.hint.setText(message)

    def _cancel(self) -> None:
        self.selection.stop()
        self._pending_controls.hide()
        self.confirm_button.setEnabled(False)
        self.add_button.setEnabled(self._data is not None)
        self.hint.setText('可新增区域；点击下方区域查看结果。' if self.regions else '暂无区域。')

    def _confirm(self) -> None:
        if self._data is None or self.selection.pending is None:
            return
        try:
            region = analyze_region(self._data, self.selection.pending)
        except SurfaceAnalysisError as error:
            self.hint.setText(f'区域无效：{error} 请调整矩形或取消。')
            return
        self.regions.append(region)
        self._cancel()
        self._rebuild_rows()
        self._open(region)

    def _rebuild_rows(self) -> None:
        while self._rows.count():
            item = self._rows.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self.view_buttons.clear()
        self.delete_buttons.clear()
        for number, region in enumerate(self.regions, 1):
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            view = QPushButton(f'区域{number}')
            view.setCheckable(True)
            view.setChecked(region is self._active)
            view.setToolTip(f'查看区域{number}的二维图、三维图和 Sa/Sq/PV')
            view.clicked.connect(partial(self._open, region))
            remove = QPushButton('删除')
            remove.setAccessibleName(f'删除区域{number}')
            remove.clicked.connect(partial(self._remove, region))
            layout.addWidget(view, 1)
            layout.addWidget(remove)
            self._rows.addWidget(row)
            self.view_buttons.append(view)
            self.delete_buttons.append(remove)
            if region in self.dialogs:
                self.dialogs[region].rename(number)
        self.selection.show_regions(self.regions, self._active)

    def _open(self, region: PlaneRegion) -> None:
        self._active = region
        self._activate_map()
        for button, saved in zip(self.view_buttons, self.regions, strict=True):
            button.setChecked(saved is region)
        self.selection.show_regions(self.regions, region)
        dialog = self.dialogs.get(region)
        if dialog is None:
            dialog = PlaneRegionDialog(region, self.regions.index(region) + 1, self.window())
            dialog.finished.connect(partial(self._dialog_closed, region))
            self.dialogs[region] = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _dialog_closed(self, region: PlaneRegion, result: int) -> None:
        self.dialogs.pop(region, None)

    def _remove(self, region: PlaneRegion) -> None:
        dialog = self.dialogs.pop(region, None)
        if dialog is not None:
            dialog.close()
        self.regions.remove(region)
        if self._active is region:
            self._active = None
        self._rebuild_rows()
        self.hint.setText(f'已保存 {len(self.regions)} 个区域，可继续新增。')

    def shutdown(self) -> None:
        self.set_source(None)
