from __future__ import annotations
"""应用主入口。

职责很简单：
- 创建 Qt 应用对象
- 初始化主窗口
- 启动事件循环
"""

import sys

from app import APP_NAME
from app.graphics_startup import RELAUNCH_MARKER, configure_packaged_gpu, relaunch_for_gpu_preference
from app.runtime_paths import resource_path
from app.update_checker import cleanup_cached_installers


def main(argv: list[str] | None = None) -> int:
    """创建并启动 GUI，返回 Qt 事件循环退出码。"""
    args = list(sys.argv[1:] if argv is None else argv)
    if "--smoke-test-bridgev2" in args or "--smoke-test-bridgev2-centroid" in args:
        from app.reconstruction.bridgev2 import smoke_test
        from app.reconstruction.bridge_config import BRIDGE_MODES, CENTROID
        modes = [CENTROID] if "--smoke-test-bridgev2-centroid" in args else BRIDGE_MODES
        try:
            return 0 if all(smoke_test(mode) for mode in modes) else 1
        except (OSError, RuntimeError, ValueError) as error:
            if sys.stderr is not None:
                print(error, file=sys.stderr)
            return 1
    if "--smoke-test-imports" in args:
        from app.gui.main_window import MainWindow
        # 正常首屏不再导入这些模块，发布自检仍需覆盖所有按需加载的页面和绘图后端。
        from app.gui.surface_analysis_page import PlaneAnalysisPage, StepAnalysisPage
        from app.gui.comparison_page import ComparisonAnalysisPage
        from app.gui.plot_toolbar import PlotToolbar
        from app.gui.worker import AnalysisWorker
        from app.plotting.preview import SurfaceCanvas, ComparisonCanvas
        from app.reconstruction.antivib_workflow import analyze_antivib
        from app.reconstruction.antivib_runtime.source_spectrum import measured_spectrum
        from spectra_f_v4.api import reconstruct as reconstruct_sfv4
        from spectra_f_v4.direct_height import _peaks
        import numpy as np

        _ = (MainWindow, PlaneAnalysisPage, StepAnalysisPage, ComparisonAnalysisPage,
             PlotToolbar, AnalysisWorker, SurfaceCanvas, ComparisonCanvas,
             analyze_antivib, measured_spectrum(), reconstruct_sfv4)
        # 实际编译并执行找峰内核，检测分发包缺少 LLVM 或运行库的情况。
        peak, _, _ = _peaks(np.array([[0., 1., 0., 0.]], np.float32), np.array([2.]),
                            np.array([1.]), 4, .05)
        if not np.allclose(peak, [.05]):
            return 1
        return 0

    # 先登记 EXE，再加载图形库；安装器可在首次正常启动前单独执行此入口。
    if "--configure-gpu" in args:
        return 1 if configure_packaged_gpu().error else 0
    if "--skip-gpu-preference" not in args:
        preference = configure_packaged_gpu()
        if preference.changed and RELAUNCH_MARKER not in args:
            relaunch_for_gpu_preference(args)
            return 0

    if "--render-diagnostics" in args:
        from app.render_diagnostics import run_render_diagnostics
        output = args[args.index("--render-diagnostics") + 1]
        antialiasing = "msaa" if "--benchmark-msaa" in args else "fxaa"
        return run_render_diagnostics(output, antialiasing)

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)

    cleanup_cached_installers()

    from app.gui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(QIcon(str(resource_path("assets/app_icon.ico"))))
    window = MainWindow()
    if "--skip-gpu-preference" not in args and preference.error:
        window._append_log(preference.error)
    window.resize(1400, 900)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
