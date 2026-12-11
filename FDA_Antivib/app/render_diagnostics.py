"""用同一 Qt/VTK 表面路径测量源码和安装版的实际显卡及完整帧耗时。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
from PySide6.QtCore import QEventLoop, QTimer, Qt
from PySide6.QtWidgets import QApplication

from app import __version__
from app.gui.surface_analysis_page import Surface3DCanvas


def run_render_diagnostics(output: str, antialiasing: Literal["fxaa", "msaa"] = "fxaa") -> int:
    """显卡完成绘制后才计时；固定网格、窗口大小和相机运动用于公平比较。"""
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    app = QApplication.instance() or QApplication([])
    canvas = Surface3DCanvas()
    canvas.resize(1000, 750)
    canvas.show()
    app.processEvents()
    rows, columns = 1024, 1280
    y, x = np.mgrid[:rows, :columns]
    data = np.sin(x / 21) + np.cos(y / 31) + 0.1 * np.sin((x + y) / 3)
    heartbeat: list[float] = []
    heartbeat_timer = QTimer(canvas)
    heartbeat_timer.timeout.connect(lambda: heartbeat.append(perf_counter()))
    heartbeat_timer.start(20)
    ready_timer = QTimer(canvas)
    deadline = QTimer(canvas)
    deadline.setSingleShot(True)
    loop = QEventLoop()
    deadline.timeout.connect(loop.quit)
    ready_timer.timeout.connect(
        lambda: loop.quit() if canvas._surface_jobs.callback is None else None,
    )
    path = Path(output).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        started = perf_counter()
        canvas.draw_surface(data, "GPU rendering diagnostic")
        submit_ms = (perf_counter() - started) * 1000
        ready_timer.start(20)
        deadline.start(60000)
        loop.exec()
        if canvas._surface_jobs.callback is not None or canvas._plotter is None:
            path.write_text(json.dumps({"error": "三维表面准备超时或失败。"}), encoding="utf-8")
            return 1
        build_seconds = perf_counter() - started
        plotter = canvas._plotter
        if antialiasing == "msaa":
            plotter.disable_anti_aliasing()
            plotter.enable_anti_aliasing("msaa", multi_samples=4)
        render_window = plotter.render_window
        render_window.Render()
        render_window.WaitForCompletion()
        frames: list[float] = []
        for _ in range(28):
            plotter.camera.Azimuth(1)
            started = perf_counter()
            render_window.Render()
            render_window.WaitForCompletion()
            frames.append((perf_counter() - started) * 1000)
        # 前四帧仅用于驱动预热，完整 GPU 同步包含在每一帧计时内。
        measured = frames[4:]
        meshes = [actor.mapper.dataset for actor in plotter.actors.values()
                  if hasattr(actor, "mapper") and hasattr(actor.mapper, "dataset")
                  and "height" in actor.mapper.dataset.point_data]
        mesh = meshes[0]
        report = {
            "app_version": __version__, "frozen": bool(getattr(sys, "frozen", False)),
            "executable": sys.executable, "antialiasing": antialiasing,
            "capabilities": render_window.ReportCapabilities().split("OpenGL extensions:")[0],
            "rows": rows, "columns": columns, "points": mesh.n_points,
            "triangles": mesh.n_cells, "render_size": list(render_window.GetSize()),
            "multisamples": render_window.GetMultiSamples(),
            "fxaa": bool(plotter.renderer.GetUseFXAA()),
            "submit_ms": submit_ms, "first_surface_seconds": build_seconds,
            "frame_median_ms": float(np.median(measured)),
            "frame_p95_ms": float(np.percentile(measured, 95)),
            "heartbeat_max_gap_ms": float(max(np.diff(heartbeat)) * 1000) if len(heartbeat) > 1 else None,
            "raw_height_unchanged": bool(np.array_equal(np.sort(mesh["height"]), np.sort(data.ravel()))),
        }
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        plotter.screenshot(str(path.with_suffix(".png")))
        return 0 if report["raw_height_unchanged"] and mesh.n_points == data.size else 1
    finally:
        heartbeat_timer.stop()
        ready_timer.stop()
        deadline.stop()
        canvas.shutdown()
        canvas.close()
