"""平面二维图上的临时框选及已确认区域标记。"""
from typing import TYPE_CHECKING, Final

from matplotlib.backend_bases import MouseEvent
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.widgets import RectangleSelector
from PySide6.QtCore import QObject, Signal

from app.core.plane_regions import PlaneRegion, RegionBounds, rectangle_bounds
from app.core.surface_options import SurfaceAnalysisError

if TYPE_CHECKING:
    from app.gui.surface_analysis_page import ResultFigureCanvas

REGION_COLORS: Final = ('#ffbf00', '#00d4ff', '#ff75c3', '#91ef87', '#bda0ff', '#ff9368')


class PlaneRegionSelection(QObject):
    """临时矩形只有确认后才成为已保存区域。"""

    changed = Signal(bool, str)
    cancelled = Signal()

    def __init__(self, canvas: 'ResultFigureCanvas') -> None:
        super().__init__(canvas)
        self.canvas = canvas
        self.selector: RectangleSelector | None = None
        self.pending: RegionBounds | None = None
        self.annotations: list[tuple[Rectangle, Text]] = []
        self._shape = (0, 0)
        self._toolbar_enabled = True
        self._key_connection = self.canvas.mpl_connect('key_press_event', self._on_key)

    def begin(self, shape: tuple[int, int]) -> None:
        self.stop()
        self._shape = shape
        toolbar = self.canvas.toolbar
        if toolbar is not None:
            # 平移/缩放与矩形拖拽争用鼠标，进入选择前先退出导航模式。
            if str(toolbar.mode).startswith('pan'):
                toolbar.pan()
            if str(toolbar.mode).startswith('zoom'):
                toolbar.zoom()
            self._toolbar_enabled = toolbar.isEnabled()
            toolbar.setEnabled(False)
        self.selector = RectangleSelector(
            self.canvas.figure.axes[0], self._on_rectangle, button=[1],
            useblit=True, interactive=True, spancoords='pixels', minspanx=3, minspany=3,
            state_modifier_keys={'rotate': 'not-used'},
            props={'facecolor': '#ffbf00', 'edgecolor': '#111827', 'alpha': .3},
        )

    def _on_rectangle(self, press: MouseEvent, release: MouseEvent) -> None:
        if self.selector is None:
            return
        if press.xdata is None or press.ydata is None or release.xdata is None or release.ydata is None:
            return
        try:
            self.pending = rectangle_bounds((press.xdata, press.ydata), (release.xdata, release.ydata), self._shape)
        except SurfaceAnalysisError as error:
            self.pending = None
            self.changed.emit(False, str(error))
            return
        left, top, right, bottom = self.pending
        self.changed.emit(True, f'待确认：X {left}–{right - 1}，Y {top}–{bottom - 1}（像素）。')

    def _on_key(self, event) -> None:
        if self.selector is not None and event.key in ('escape', 'esc'):
            # 交由面板一起取消按钮状态，避免只移除矩形却无法再次新增。
            self.cancelled.emit()

    def stop(self) -> None:
        """断开旧 selector，恢复工具栏，防止取消后继续接收拖拽。"""
        if self.selector is not None:
            self.selector.set_active(False)
            self.selector.set_visible(False)
            self.selector.disconnect_events()
            for artist in self.selector.artists:
                artist.remove()
            self.selector = None
            if self.canvas.toolbar is not None:
                self.canvas.toolbar.setEnabled(self._toolbar_enabled)
        self.pending = None
        self.canvas.draw_idle()

    def show_regions(self, regions: list[PlaneRegion], active: PlaneRegion | None) -> None:
        for patch, label in self.annotations:
            patch.remove()
            label.remove()
        self.annotations.clear()
        axes = self.canvas.figure.axes[0]
        for index, region in enumerate(regions):
            left, top, right, bottom = region.bounds
            color = REGION_COLORS[index % len(REGION_COLORS)]
            # 矩形沿像素外缘显示，和切片实际包含的像素完全一致。
            patch = Rectangle((left - .5, top - .5), right - left, bottom - top,
                              fill=False, edgecolor=color, linewidth=3 if region is active else 1.5)
            axes.add_patch(patch)
            label = axes.text(left, top, f'区域{index + 1}', color=color, weight='bold',
                              va='top', bbox={'facecolor': '#111827', 'alpha': .8, 'pad': 2, 'edgecolor': 'none'})
            self.annotations.append((patch, label))
        self.canvas.draw_idle()

    def clear(self) -> None:
        self.stop()
        self.show_regions([], None)
