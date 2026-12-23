"""启动时仅构建首屏，首次访问时仍使用原有页面与画布。"""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def test_first_paint_does_not_load_plotting_or_analysis_pages():
    # 单独的解释器保证之前的 GUI 用例没有提前填充模块缓存。
    code = """
import sys
from PySide6.QtWidgets import QApplication
from app.gui.main_window import MainWindow
app = QApplication([])
w = MainWindow()
w.resize(1400, 900)
w.show()
app.processEvents()
assert w.main_pages.count() == 5 and w.main_pages.currentIndex() == 0
assert w.empty_title.isVisible()
for key in ('v8_3_1_bridgev2_peak', 'v8_3_1_bridgev2_centroid', 'normal'):
    w.analysis_method.setCurrentIndex(w.analysis_method.findData(key))
w.close()
app.processEvents()
for name in ('matplotlib', 'pyvista', 'pyvistaqt', 'scipy.signal',
             'app.gui.surface_analysis_page', 'app.gui.comparison_page',
             'app.reconstruction.bridgev2'):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, check=True, timeout=90,
                   env=dict(os.environ, QT_QPA_PLATFORM="offscreen", PYVISTA_OFF_SCREEN="true"))


def test_pages_and_canvases_are_reused(qtbot):
    from PySide6.QtWidgets import QAbstractSpinBox
    from app.gui.main_window import MainWindow

    w = MainWindow()
    qtbot.addWidget(w)
    for index, attribute in ((1, 'plane_analysis_page'), (2, 'step_analysis_page'),
                             (3, 'comparison_analysis_page')):
        assert attribute not in vars(w)
        w._select_main_page(index)
        page = getattr(w, attribute)
        assert w.main_pages.currentWidget() is page
        assert all(s.property("wheelGuard") for s in page.findChildren(QAbstractSpinBox))
        w._select_main_page(0)
        w._select_main_page(index)
        assert w.main_pages.currentWidget() is page
    w._select_main_page(0)
    assert w.main_pages.count() == 5
    assert 'h_prime_surface_canvas' not in vars(w)
    canvas = w.h_prime_canvas
    assert w.h_prime_canvas is canvas
    assert w._plot_tabs['h_prime'].isAncestorOf(canvas)
    assert 'h_prime_surface_canvas' not in vars(w)
    w.close()


def test_latest_surface_uses_original_tab_and_does_not_initialize_siblings(qtbot):
    from types import SimpleNamespace
    from app.gui.main_window import MainWindow

    w = MainWindow()
    qtbot.addWidget(w)
    w.analysis_method.setCurrentIndex(w.analysis_method.findData('normal'))
    a = np.arange(120., dtype=float).reshape(10, 12)
    w._result = SimpleNamespace(h=a, h_prime=a + 1, extras={'analysis_method': 'normal'})
    w._pending_surface_tabs = {'surface', 'h_prime_surface', 'comparison'}
    target = w._plot_tabs['h_prime_surface']
    idx = w.tabs.indexOf(target)
    assert idx >= 0
    w._render_pending_surface_tab(idx)
    canvas = w.h_prime_surface_canvas
    assert target.isAncestorOf(canvas)
    np.testing.assert_array_equal(canvas._z_values, a + 1)
    assert 'surface_canvas' not in vars(w) and 'comparison_canvas' not in vars(w)
    w._render_pending_surface_tab(idx)
    assert canvas is w.h_prime_surface_canvas
    assert w._pending_surface_tabs == {'surface', 'comparison'}
    w.close()
    assert canvas._shutdown
    assert 'surface_canvas' not in vars(w) and 'comparison_canvas' not in vars(w)


def test_installer_includes_the_complete_onedir_build():
    spec = (ROOT / 'packaging/data_analysis.spec').read_text(encoding='utf-8-sig')
    iss = (ROOT / 'packaging/data_analysis.iss').read_text(encoding='utf-8-sig')
    build = (ROOT / 'scripts/build_windows_exe.ps1').read_text(encoding='utf-8-sig')
    assert 'exclude_binaries=True' in spec and 'COLLECT(' in spec
    assert 'a.binaries' in spec.split('COLLECT(')[1] and 'a.datas' in spec.split('COLLECT(')[1]
    assert r'..\dist\分析程序\*' in iss and 'recursesubdirs' in iss
    assert r'dist\分析程序\分析程序.exe' in build
