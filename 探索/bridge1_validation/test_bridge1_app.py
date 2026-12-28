"""桥接工作流的界面、单位、K0 预览与端到端回归。"""
from pathlib import Path
import os
import shutil
import sys

import numpy as np
import pytest
from scipy.io import savemat

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "FDA_Antivib"))

from app.reconstruction.engine import analyze, preview_spectrum

LEGACY = "v8_3_1_bridge1"
PEAK = "v8_3_1_bridgev2_peak"
CENTROID = "v8_3_1_bridgev2_centroid"
IMPROVED = "v8_3_1_bridgev2_centroid_improved"
B = "v8_3_1_bridgev2_centroid_arma11"
D_REFIT = "v8_3_1_bridgev2_centroid_arma21_refit"


def sample_cube():
    y, x, t = np.ogrid[:40, :48, :121]
    d = 50*t - (3000 + 6*y - 2*x)
    wave = 1100*np.exp(-.5*(d/455)**2)*np.cos((4*np.pi/570)*d+.3)
    noise = np.random.default_rng(72).normal(0, 10, wave.shape)
    return np.rint(2048+wave+noise).astype(np.float32)


@pytest.mark.parametrize("mode", [PEAK, CENTROID, IMPROVED, B, D_REFIT])
def test_controls_keep_manual_value_and_show_full_scan(tmp_path, mode):
    from PySide6.QtWidgets import QApplication
    from app.gui.main_window import MainWindow
    from app.gui.worker import GlobalK0Worker

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        assert window.analysis_method.findData(LEGACY) == -1
        index = window.analysis_method.findData(mode)
        assert index >= 0
        window.analysis_method.setCurrentIndex(index)
        window.folder_edit.setText(str(tmp_path))
        assert window.fixed_k0.isEnabled() and not window.fixed_k0.isHidden()
        assert window.window_size.isHidden()
        assert not window.auto_k0_button.isHidden()
        window.fixed_k0.setValue(10.9)
        assert window._build_params().fixed_k0 == pytest.approx(10.9)
        other = CENTROID if mode == PEAK else PEAK
        window.analysis_method.setCurrentIndex(window.analysis_method.findData(other))
        assert window._build_params().fixed_k0 is None
        assert window.fixed_k0.value() == 0
        window.analysis_method.setCurrentIndex(index)
        assert window._build_params().fixed_k0 == pytest.approx(10.9)
        window.fixed_k0.setValue(0)
        assert window._build_params().fixed_k0 is None
        a = sample_cube()
        f = tmp_path / 'scan.mat'
        savemat(f, {'inten_mtr': a})
        worker = GlobalK0Worker(tmp_path, .05, .1, 'none', .5, 'none', data_source='mat_file',
                                mat_path=f, analysis_method=mode, window_size=1)
        ok, errors = [], []
        worker.finished.connect(ok.append)
        worker.failed.connect(errors.append)
        worker.run()
        assert not errors and len(ok) == 1
        assert ok[0]['fft_length'] == a.shape[2]
        assert 'active_range' not in ok[0]
        assert ok[0]['analysis_method'] == mode
        ref = preview_spectrum(a, .05, analysis_method='high2g' if mode == PEAK else mode, window_size=3)
        assert ok[0]['k0_value'] == pytest.approx(ref['k0_value'], abs=1e-10)
        window.fixed_k0.setValue(10.9)
        window._handle_auto_k0_finished(ok[0])
        assert window._build_params().fixed_k0 is None
        assert window.fixed_k0.value() == pytest.approx(ref['k0_value'], abs=1e-6)
        window.analysis_method.setCurrentIndex(window.analysis_method.findData('gfda-metro'))
        assert not window.fixed_k0.isEnabled()
        window.analysis_method.setCurrentIndex(index)
        assert not window.fixed_k0.isHidden()
        window.analysis_method.setCurrentIndex(window.analysis_method.findData(other))
        assert window.fixed_k0.value() == 0
        assert window._auto_k0_result is None
    finally:
        window.close()
        app.processEvents()


def test_centroid_uses_only_connected_clean_lobe():
    # 两个相邻频点的功率比为 4:1，分离的强边带不能改变主瓣重心。
    n = 120
    phase = 2*np.pi*np.arange(n)/n
    signal = 2000 + 600*np.cos(19*phase) + 300*np.cos(20*phase) + 400*np.cos(35*phase)
    cube = np.tile(signal.astype(np.float32), (40, 56, 1))
    cube[0, 0, 60] = 4095
    cube[0, 1] = 2000
    result = preview_spectrum(cube, .05, analysis_method=CENTROID)
    assert result['candidate_count'] == 40*56-2
    assert result['k0_value'] == pytest.approx(19.2*np.pi/(n*.05), abs=1e-6)
    assert result['k0_value'] != pytest.approx(preview_spectrum(cube, .05, analysis_method=PEAK)['k0_value'])


def test_centroid_rejects_dark_and_nonuniform():
    with pytest.raises(ValueError, match="有效像素"):
        preview_spectrum(np.zeros((32, 24, 100)), .05, analysis_method=CENTROID)
    with pytest.raises(ValueError, match="均匀"):
        preview_spectrum(sample_cube(), .05, analysis_method=CENTROID, sample_positions_um=np.arange(121))


def test_bridgev2_algorithms_are_registered():
    from app.reconstruction.bridge_config import BRIDGE_MODES

    assert set(BRIDGE_MODES) == {PEAK, CENTROID, IMPROVED, B, D_REFIT}
    with pytest.raises(ValueError, match="未知重建模式"):
        analyze(sample_cube(), .05, LEGACY)
    with pytest.raises(ValueError, match="未知重建模式"):
        preview_spectrum(sample_cube(), .05, analysis_method=LEGACY)


@pytest.mark.parametrize("mode", [PEAK, CENTROID, IMPROVED, B, D_REFIT])
def test_validation_and_matlab_dependency(monkeypatch, mode):
    monkeypatch.setattr(shutil, 'which', lambda _: None)
    with pytest.raises(ValueError, match='K0'):
        analyze(sample_cube(), .05, mode, common_k0=50)
    with pytest.raises(ValueError, match='计数'):
        analyze(sample_cube()*16, .05, mode)
    if mode == PEAK:
        with pytest.raises(RuntimeError, match='MATLAB'):
            analyze(sample_cube(), .05, mode)
    else:
        assert analyze(sample_cube(), .05, mode)["bridgev2_backend"] == "python"


@pytest.mark.parametrize("mode,power", [
    pytest.param(PEAK, 16, marks=pytest.mark.skipif(not shutil.which('matlab'), reason='本机未安装 MATLAB')),
    (CENTROID, 2),
    (IMPROVED, 2),
    (B, 2),
    (D_REFIT, 2),
])
def test_automatic_manual_real_process_and_export(tmp_path, mode, power):
    from app.core.result_model import AnalysisResult
    from app.pipeline.session import AnalysisParams, AnalysisSession
    from app.plotting.paper import save_paper_figures
    from app.gui.worker import AnalysisWorker
    a = sample_cube()
    a[0, 0, 60] = 4095
    f = tmp_path / 'input.mat'
    savemat(f, {'inten_mtr': a})
    params = AnalysisParams(tmp_path, 0, .05, None, 3, "weighted", "exe",
                            data_source='mat_file', mat_path=f, analysis_method=mode)
    worker = AnalysisWorker(params)
    out, errors = [], []
    worker.finished.connect(out.append)
    worker.failed.connect(errors.append)
    worker.run()
    assert not errors and len(out) == 1
    auto = out[0]
    assert auto.extras['analysis_method'] == mode
    assert auto.extras['bridgev2_algorithm'] == mode.replace('_', '-')
    assert auto.extras['bridgev2_gauge_power'] == power
    assert auto.extras['k0_source'] == 'automatic'
    assert auto.extras['frame_count'] == a.shape[2]
    assert auto.k0_value == pytest.approx(preview_spectrum(a, .05, analysis_method=mode)['k0_value'], abs=1e-7)
    assert auto.h_prime.dtype == np.float64 and np.isnan(auto.h_prime[0, 0])
    assert np.isfinite(auto.h_prime).sum() == a.shape[0]*a.shape[1]-1
    manual = AnalysisResult.from_mapping(analyze(a, .05, mode, start_um=1.5, common_k0=auto.k0_value))
    assert manual.extras['k0_source'] == 'manual'
    np.testing.assert_allclose(manual.h_prime, auto.h_prime + 1500, atol=1e-6, rtol=0, equal_nan=True)
    assert np.isnan(manual.extras['scan_positions_used_um'][~manual.extras['bridgev2_support']]).all()
    assert np.isnan(manual.extras['scan_step_used_um'][~manual.extras['bridgev2_step_support']]).all()
    exported = AnalysisSession(params).export_text_results(auto, tmp_path)
    assert mode in exported['h_prime'].name
    assert len(exported) == 5 and "phi0" not in exported
    np.testing.assert_equal(np.loadtxt(exported["h_prime"]), auto.h_prime)
    figures = save_paper_figures(auto, tmp_path)
    assert set(figures) == {"h_prime_2d", "h_prime_3d"}
    assert all(mode in f.name and f.stat().st_size for f in figures.values())
