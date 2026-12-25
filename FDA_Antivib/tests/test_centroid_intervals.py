"""重心改进版的帧间隔、有效帧选择和桌面入口。"""
import numpy as np
import pytest

from app.reconstruction.bridge_config import BRIDGE_MODES, CENTROID, PEAK
from app.reconstruction.engine import analyze, preview_spectrum


MODE = "v8_3_1_bridgev2_centroid_improved"


def _scan(split):
    row, col, frame = np.ogrid[:120, :120, :171]
    height = 1900 + 1.2*row - 1.2*col + (4650 if split else 900)*(col >= 60)
    delay = 50*frame + 8*np.sin(2*np.pi*.31*frame) - height
    intensity = 2048 + 1050*np.exp(-.5*(delay/430)**2)*np.cos(4*np.pi/570*delay + .3)
    return np.rint(intensity + np.random.default_rng(76).normal(0, 7, intensity.shape)).astype(np.uint16)


def test_short_runs_and_boundaries():
    from app.reconstruction.bridge_centroid.intervals import continuous_support

    mask = np.zeros(40, dtype=bool)
    mask[0:5] = mask[7:13] = mask[15:17] = mask[21:34] = mask[39] = True
    expected = np.zeros_like(mask)
    expected[7:13] = expected[21:34] = True
    np.testing.assert_array_equal(expected, continuous_support(mask))
    assert mask.sum() == 27
    with pytest.raises(ValueError, match="连续"):
        continuous_support(mask[:7])


@pytest.mark.parametrize("split", [False, True])
def test_interval_reconstruction(monkeypatch, split):
    from app.reconstruction.bridge_centroid import clock

    def forbidden(*args, **kwargs):
        pytest.fail("改进版仍调用显式周期运动估计")

    monkeypatch.setattr(clock, "_periodic_start", forbidden)
    assert BRIDGE_MODES[MODE] == "v8.3.1-重心改进版"
    cube = _scan(split)
    preview = preview_spectrum(cube, .05, analysis_method=MODE)
    assert preview["analysis_method"] == MODE
    data = analyze(cube, .05, MODE, start_um=1.1, common_k0=2*np.pi/.57)
    assert data["analysis_method"] == MODE and data["bridgev2_backend"] == "python"
    assert data["bridgev2_bridged"] == split
    assert data["h_prime"].shape == cube.shape[:2]
    assert np.isfinite(data["h_prime"]).all()
    valid = data["bridgev2_support"]
    fit = data["bridgev2_fit"]
    edges = data["bridgev2_step_support"]
    assert edges.any() and not edges.all()
    assert not np.any(edges & ~(valid[:-1] & valid[1:]))
    assert not np.any(np.isfinite(data["scan_step_used_um"][~edges]))
    initial = np.diff(data["bridgev2_initial_positions_um"])
    final = np.diff(data["bridgev2_model_positions_um"])
    np.testing.assert_allclose(initial[~edges], final[~edges], atol=1e-12, rtol=0)
    np.testing.assert_allclose(final[edges], data["scan_step_used_um"][edges], atol=1e-12)
    np.testing.assert_array_equal(np.flatnonzero(edges), fit["freeIntervals"])
    if split:
        a, b = data["bridgev2_islands"][:2]
        assert b[0] > a[-1]+1 and not edges[a[-1]:b[0]].any()
        assert not valid[a[-1]+1:b[0]].any()
    else:
        assert "rms" in data["bridgev2_validation"]


def test_isolated_pair_stays_in_initialization_only(monkeypatch):
    from app.reconstruction import bridge_centroid as module

    def artificial_gap(ref, visible, **kwargs):
        strict = np.zeros_like(visible)
        strict[13:75] = strict[77:79] = True
        return [np.arange(13, 79)], strict, visible, "single_connected", np.inf

    monkeypatch.setattr(module, "detect_islands", artificial_gap)
    d = analyze(_scan(False), .05, MODE)
    assert d["k0_source"] == "automatic"
    from app.core.result_model import AnalysisResult
    from app.plotting.bridge_panels import ORDER, panel_profiles
    from app.plotting.origin_project import _legend_name
    profile = panel_profiles(AnalysisResult.from_mapping(d), ORDER)[1]
    assert [_legend_name(c.name) for c in profile.curves] == ["Initial", "Recovered", "Predicted"]
    predicted = profile.curves[2]
    assert predicted.y[predicted.x == 79].item() == pytest.approx(profile.curves[0].y[77])
    fit = d["bridgev2_fit"]
    np.testing.assert_array_equal([77, 78], fit["isolatedFrames"])
    np.testing.assert_array_equal(np.arange(13, 75), fit["activeFrames"])
    assert not d["bridgev2_support"][75:].any()
    assert not d["bridgev2_step_support"][74:].any()
    np.testing.assert_allclose(np.diff(d["bridgev2_initial_positions_um"])[74:],
                               np.diff(d["bridgev2_model_positions_um"])[74:], atol=1e-12, rtol=0)


def test_method_selector(qtbot):
    from app.gui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    menu = window.analysis_method
    assert [menu.itemData(i) for i in range(menu.count())] == [
        "normal", "high", "high1g", "high2g", "high2g-new", "high2g-64",
        "gfda", "gfda_1", PEAK, CENTROID, MODE, "gfda-metro", "fda",
    ]
    for index in range(menu.count()):
        menu.setCurrentIndex(index)
    menu.setCurrentIndex(menu.findData(MODE))
    assert menu.currentText() == "v8.3.1-重心改进版"
    assert window.fixed_k0.isEnabled()
