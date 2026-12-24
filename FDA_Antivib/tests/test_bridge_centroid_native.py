"""重心版应通过主程序入口在本进程重建，并提供真实迭代与观测记录。"""

import numpy as np
import pytest

from app.core.result_model import AnalysisResult
from app.reconstruction.bridge_config import CENTROID
from app.reconstruction.engine import analyze


@pytest.fixture(scope="module")
def disconnected_scan():
    row, col, frame = np.ogrid[:36, :40, :171]
    height = 1900 + 2*row - 2*col + 4650*(col >= 20)
    z = 50*frame + 20*np.sin(2*np.pi*.31*frame)
    delay = z - height
    intensity = 2048 + 1050*np.exp(-.5*(delay/430)**2)*np.cos(4*np.pi/570*delay + .3)
    intensity += np.random.default_rng(76).normal(0, 7, intensity.shape)
    cube = np.rint(intensity).astype(np.uint16)
    cube[0, 0, 50] = 4095
    return cube, z.ravel()


def test_centroid_native_solver_and_diagnostics(monkeypatch, disconnected_scan):
    from app.reconstruction import bridgev2

    def no_process(*args, **kwargs):
        pytest.fail("重心版调用了 MATLAB 进程")

    monkeypatch.setattr(bridgev2, "_run_matlab", no_process)
    cube, _ = disconnected_scan
    auto = analyze(cube, .05, CENTROID)
    manual = analyze(cube, .05, CENTROID, common_k0=auto["k0_value"], start_um=1.5)
    assert auto["bridgev2_backend"] == "python"
    assert auto["k0_source"] == "automatic" and manual["k0_source"] == "manual"
    assert auto["bridgev2_gauge_power"] == 2 and auto["bridgev2_bridged"]
    np.testing.assert_allclose(auto["h_prime"] + 1500, manual["h_prime"], atol=1e-8, equal_nan=True)
    assert np.isnan(auto["h_prime"][0, 0])
    assert np.isfinite(auto["h_prime"]).sum() >= cube.shape[0]*cube.shape[1] - 2
    active = auto["bridgev2_support"]
    np.testing.assert_equal(np.isfinite(auto["scan_positions_used_um"]), active)
    np.testing.assert_equal(np.isfinite(auto["scan_step_used_um"]), auto["bridgev2_step_support"])
    assert active.any() and ~active.all()
    assert np.isfinite(auto["bridgev2_model_positions_um"]).all()
    np.testing.assert_array_equal(auto["bridgev2_support"], np.isfinite(auto["scan_positions_used_um"]))
    assert auto["bridgev2_initial_spectrum"].shape == auto["bridgev2_complex_spectrum"].shape
    assert np.linalg.norm(auto["bridgev2_initial_spectrum"]) == pytest.approx(1)
    power = abs(auto["bridgev2_complex_spectrum"])**2
    assert np.average(auto["bridgev2_k_axis"], weights=power) == pytest.approx(auto["k0_value"], rel=1e-7)
    fit = auto["bridgev2_fit"]
    assert len(fit["objective"]) == auto["bridgev2_iterations"] == fit["acceptedSteps"] + 1
    assert np.all(fit["dataLoss"] >= 0)
    change = np.diff(fit["objective"])
    assert np.all(change[~fit["regularizerReset"][1:]] <= 1e-7)
    assert auto["bridgev2_waveforms"]["intensity"].shape == (2, cube.shape[-1])


def test_diagnostic_observations_and_parameter_history(disconnected_scan):
    from app.reconstruction.bridge_centroid.model import sample_references

    cube, _ = disconnected_scan
    d = analyze(cube, .05, CENTROID, start_um=1.2)
    assert "bridgev2_envelope" in d
    data = d["bridgev2_envelope"]
    ref = sample_references(cube, 4095)
    env = ref.envelope()
    valid = (env > 4.5 * ref.noise) & (env > .035 * env.max(axis=1, keepdims=True))
    np.testing.assert_array_equal(valid.sum(axis=0), data["count"])
    np.testing.assert_array_equal(np.sort(env.argmax(axis=1)) + 1, data["peakFrame"])
    np.testing.assert_allclose(1., data["matrix"].max(axis=1))
    np.testing.assert_array_equal(d["bridgev2_support"], np.isfinite(d["bridgev2_position_std_nm"]))
    np.testing.assert_array_equal(d["bridgev2_step_support"], np.isfinite(d["bridgev2_step_std_nm"]))
    assert np.all(d["bridgev2_position_std_nm"][d["bridgev2_support"]] >= 0)
    assert np.isnan(d["bridgev2_step_std_nm"][~d["bridgev2_step_support"]]).all()
    a = d["bridgev2_alignment"]
    assert a["raw"].shape == (3, cube.shape[-1])
    np.testing.assert_allclose(a["raw"], a["dc"] + a["gain"] * a["normalized"])
    np.testing.assert_allclose(a["estimatedNm"] - a["nominalNm"],
                               np.broadcast_to(1000*d["scan_position_correction_um"], a["raw"].shape),
                               atol=1e-9, equal_nan=True)
    fit = d["bridgev2_fit"]
    assert fit["parameterUpdates"].shape == (fit["acceptedSteps"], 3)
    assert np.isfinite(fit["parameterUpdates"]).all() and np.all(fit["parameterUpdates"] >= 0)


def test_centroid_plots_and_export(tmp_path, disconnected_scan):
    from matplotlib.figure import Figure
    from app.plotting.bridge_diagnostics import FIGURE_LABELS, TRAJECTORY, Trajectory, draw_bridge_figure
    from app.plotting.paper import save_paper_figures

    cube, truth = disconnected_scan
    result = AnalysisResult.from_mapping(analyze(cube, .05, CENTROID, common_k0=2*np.pi/.57))
    trace = Trajectory.from_result(result, "宽间隙振动").with_truth(truth)
    fig = Figure(figsize=(8, 5), layout="constrained")
    draw_bridge_figure(fig, TRAJECTORY, result, traces=[trace])
    assert any("仿真真值" in line.get_label() for line in fig.axes[0].lines)
    true_step_bias = trace.intervals_nm - np.diff(trace.truth_nm)
    curve = next(line for line in fig.axes[1].lines if "相对仿真真值" in line.get_label())
    np.testing.assert_equal(curve.get_ydata(), true_step_bias)
    with pytest.raises(ValueError, match="原帧"):
        trace.with_truth(truth[1:])
    paths = save_paper_figures(result, tmp_path, selected_keys=list(FIGURE_LABELS))
    assert paths.keys() == FIGURE_LABELS.keys()
    assert all(path.suffix == ".png" and path.read_bytes().startswith(b"\x89PNG") for path in paths.values())


def test_centroid_diagnostics_reaches_main_window(qtbot, disconnected_scan, monkeypatch):
    from matplotlib.figure import Figure
    from app.gui.main_window import MainWindow
    from app.plotting.bridge_diagnostics import CONVERGENCE, TRAJECTORY

    def unexpected_save(*args, **kwargs):
        pytest.fail("重建及切换诊断图时不应写入图片")

    monkeypatch.setattr(Figure, "savefig", unexpected_save)

    window = MainWindow()
    qtbot.addWidget(window)
    window.analysis_method.setCurrentIndex(window.analysis_method.findData(CENTROID))
    cube, _ = disconnected_scan
    result = analyze(cube, .05, CENTROID)
    window._handle_finished(result)
    tab = window._bridge_diagnostics_tab
    assert window.tabs.indexOf(tab) >= 0
    route = window._scan_trajectory_tab
    step_ids = np.flatnonzero(result["bridgev2_step_support"])
    assert route.axes.get_xlim() == (step_ids[0] + 1, step_ids[-1] + 2)
    assert all(item[-1] != "save_figure" for item in tab.toolbar.toolitems)
    assert len(tab.canvas.figure.axes) == 4
    tab.figure_select.setCurrentIndex(tab.figure_select.findData(TRAJECTORY))
    assert len(tab.canvas.figure.axes) == 2
    tab.figure_select.setCurrentIndex(tab.figure_select.findData(CONVERGENCE))
    assert len(tab.canvas.figure.axes) == 2
    assert tab._status.text()
    from app.plotting.origin_data import collect_profiles
    profiles = collect_profiles(route.axes, result=window._result, options=tab.figure_options())
    assert tab.figure_select.count() == 11
    for index in range(3, tab.figure_select.count()):
        tab.figure_select.setCurrentIndex(index)
        tab.canvas.draw()
        assert all(ax.has_data() for ax in tab.canvas.figure.axes)
        assert tab._status.text()
    assert len(profiles) >= 24
    assert profiles[2].name == "公共复频谱相位"
    assert profiles[1].curves[2].y.min() == 0
    assert profiles[1].curves[0].x.size > result["bridgev2_k_axis"].size
    assert len(profiles[5].curves) == 1
    assert profiles[8].log_y
    assert [p.name.split(" ")[0] for p in profiles[21:24]] == ["公共干涉波形", "残差频谱", "首尾延拓位置偏差"]
    assert profiles[9].heatmap is not None
    np.testing.assert_equal(result["bridgev2_envelope"]["matrix"], profiles[9].heatmap["matrix"])
    np.testing.assert_equal(result["bridgev2_envelope"]["count"], profiles[10].curves[0].y)
    np.testing.assert_equal(result["bridgev2_position_std_nm"], profiles[14].curves[0].y)
    np.testing.assert_equal(result["bridgev2_step_std_nm"], profiles[15].curves[0].y)
    assert profiles[15].curves[0].x[0] == 2
    from app.plotting.origin_project import _AXES, _legend_name
    for profile in profiles:
        assert _AXES[profile.xlabel].isascii() and _AXES[profile.ylabel].isascii()
        assert all(_legend_name(curve.name).isascii() for curve in profile.curves)
    assert [c.name for c in profiles[0].curves] == ["名义扫描路线", "估计扫描路线"]
    assert profiles[3].ylabel == "灰度" and profiles[3].yunit == "计数"
    assert route.origin_button.isEnabled() and tab.origin_button.isEnabled()
    np.testing.assert_allclose(np.abs(result['bridgev2_complex_spectrum']), profiles[1].curves[-1].y)
    np.testing.assert_allclose(profiles[1].curves[-1].y, profiles[1].curves[0].y[::8])
    np.testing.assert_allclose(result['bridgev2_waveforms']['intensity'][0], profiles[3].curves[0].y)
    fit = result['bridgev2_fit']
    np.testing.assert_allclose(fit['dataLoss']/fit['referenceSamples'], profiles[7].curves[0].y)
    np.testing.assert_array_equal(np.arange(1, fit['iterations']), profiles[8].curves[0].x)
    for idx in range(3):
        np.testing.assert_array_equal(fit["parameterUpdates"][:, idx], profiles[18+idx].curves[-1].y)
    dialogs = []
    def cancel(*args):
        dialogs.append(args[2])
        return "", ""
    monkeypatch.setattr("app.gui.main_window.QFileDialog.getSaveFileName", cancel)
    route.origin_button.click()
    tab.origin_button.click()
    assert not window._origin_exporting
    assert len(dialogs) == 2 and all("K0" in name and name.endswith(".opju") for name in dialogs)


def test_route_shows_only_estimated_span_and_preserves_jump(qtbot):
    from app.gui.scan_trajectory import ScanTrajectoryTab

    tab = ScanTrajectoryTab()
    qtbot.addWidget(tab)
    nominal = 1.5 + .05 * np.arange(166)
    estimated = np.full_like(nominal, np.nan)
    estimated[8:164] = nominal[8:164] + .0085
    estimated[159:164] += .252288
    support = np.isfinite(np.diff(estimated))
    tab.set_positions(nominal, estimated, support, method=CENTROID)
    assert tab.axes.get_xlim() == (9, 164)
    assert tab._selected == slice(8, 164)
    assert len(tab.axes.lines) == 2
    for line, positions in zip(tab.axes.lines, (nominal, estimated), strict=True):
        np.testing.assert_array_equal(np.arange(9, 165), line.get_xdata())
        np.testing.assert_allclose((positions[8:164] - nominal[0]) * 1000, line.get_ydata())
    assert np.diff(tab.axes.lines[1].get_ydata())[159-9] == pytest.approx(302.288)
    from app.plotting.origin_data import collect_profiles
    scan, = collect_profiles(tab.axes)
    assert len(scan.curves) == 2
    np.testing.assert_array_equal(np.arange(9, 165), scan.curves[0].x)
    np.testing.assert_allclose(tab.axes.lines[1].get_ydata(), scan.curves[1].y)


def test_route_breaks_both_lines_at_missing_steps(qtbot):
    from app.gui.scan_trajectory import ScanTrajectoryTab
    from app.reconstruction.bridge_config import PEAK

    tab = ScanTrajectoryTab()
    qtbot.addWidget(tab)
    nominal = .05 * np.arange(10)
    # 相邻两帧位置均有值时，跨越不可信的步长也不能连线。
    support = np.array([False, True, True, False, True, False, False, True, False])
    estimated = nominal.copy()
    estimated[6] = np.nan
    tab.set_positions(nominal, estimated, support, method=PEAK)
    assert tab.axes.get_xlim() == (2, 9)
    assert len(tab.axes.get_legend_handles_labels()[0]) == 2
    for color in ('#0000ff', '#ff0000'):
        drawn = []
        for line in tab.axes.lines:
            if line.get_color() == color:
                x = line.get_xdata()
                drawn.extend(x[:-1][np.diff(x) == 1])
        np.testing.assert_array_equal(np.flatnonzero(support) + 1, drawn)
    from app.plotting.origin_data import collect_profiles
    profile, = collect_profiles(tab.axes)
    for line in profile.curves:
        np.testing.assert_equal([2, 3, 4, np.nan, 5, 6, np.nan, 8, 9], line.x)
        np.testing.assert_equal(np.isnan(line.x), np.isnan(line.y))
    tab.set_positions(nominal, estimated, np.zeros_like(support), method=PEAK)
    assert not tab.axes.lines and not tab.export_button.isEnabled() and not tab.origin_button.isEnabled()


def test_comparison_keeps_repeated_folder_names_and_exports_current_view(qtbot, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QFileDialog, QInputDialog
    from app.gui.bridge_diagnostics import BridgeDiagnosticsTab
    from app.plotting.bridge_diagnostics import SPECTRUM, TRAJECTORY
    from app.plotting.paper import save_paper_figures

    # 间断的真值评价域不能产生跨缺口的步长。两个采集目录可以都叫 round_01。
    nominal = np.arange(12) * .05
    extras = dict(analysis_method=CENTROID, bridgev2_backend="python", k0_source="automatic",
                  bridgev2_k_axis=np.arange(9., 14.), bridgev2_complex_spectrum=np.ones(5, complex),
                  scan_positions_raw_um=nominal, scan_positions_used_um=nominal + .2,
                  bridgev2_model_positions_um=nominal + .2, scan_step_used_um=np.diff(nominal),
                  bridgev2_waveforms=dict(coordinates=np.array([[1, 2], [7, 8]]), frames_used=np.arange(12),
                                          intensity=np.ones((2, 12)), estimate=np.ones((2, 12))))
    result = AnalysisResult.from_mapping(dict(extras, h=np.zeros((2, 2)), h_prime=np.zeros((2, 2)),
                                              phi0=np.zeros((2, 2)), k0_value=11.))
    tab = BridgeDiagnosticsTab()
    qtbot.addWidget(tab)
    tab.set_result(result, "round_01")
    tab.figure_select.setCurrentIndex(tab.figure_select.findData(TRAJECTORY))
    truth = tmp_path / "truth.csv"
    valid = np.ones(12)
    valid[5] = 0
    np.savetxt(truth, np.c_[nominal * 1000, valid], delimiter=",")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(truth), ""))
    monkeypatch.setattr("app.gui.bridge_diagnostics.QMessageBox.warning", lambda *a: pytest.fail(str(a)))
    tab._load_truth()
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **kw: ("round_01", True))
    tab._add()
    tab.set_result(result, "round_01")
    tab.reference_select.setCurrentIndex(1)
    options = tab.figure_options()
    assert options["reference"] == 1
    assert len(options["traces"]) == 2
    assert len({trace.label for trace in options["traces"]}) == 2
    assert np.isfinite(options["traces"][0].observed_nm[5])
    assert len(tab.canvas.figure.axes) == 4
    line = next(line for line in tab.canvas.figure.axes[1].lines if "相对仿真真值" in line.get_label())
    assert np.isnan(line.get_ydata()[4:6]).all()
    assert np.isfinite(line.get_ydata()).sum() == 9
    from app.plotting.origin_data import trajectory_profiles
    charts = trajectory_profiles(options['traces'])
    assert len(charts) == 4 and charts[0].name != charts[2].name
    np.testing.assert_equal(line.get_ydata(), charts[1].curves[0].y)
    paths = save_paper_figures(result, tmp_path, [TRAJECTORY, SPECTRUM], bridge_options=options)
    assert all(path.suffix == ".png" and path.read_bytes().startswith(b"\x89PNG") for path in paths.values())
    tab._clear()
    assert len(tab.figure_options()["traces"]) == 1
