"""重心改进版的帧间隔、有效帧选择和桌面入口。"""
import numpy as np
import pytest

from app.reconstruction.bridge_config import BRIDGE_MODES, CENTROID, PEAK
from app.reconstruction.engine import analyze, preview_spectrum


MODE = "v8_3_1_bridgev2_centroid_improved"
B = "v8_3_1_bridgev2_centroid_arma11"
D_REFIT = "v8_3_1_bridgev2_centroid_arma21_refit"
D_DAMPED = "v8_3_1_bridgev2_centroid_arma21_refit_damped"


def _scan(split):
    row, col, frame = np.ogrid[:120, :120, :171]
    height = 1900 + 1.2*row - 1.2*col + (4650 if split else 900)*(col >= 60)
    delay = 50*frame + 8*np.sin(2*np.pi*.31*frame) - height
    intensity = 2048 + 1050*np.exp(-.5*(delay/430)**2)*np.cos(4*np.pi/570*delay + .3)
    return np.rint(intensity + np.random.default_rng(76).normal(0, 7, intensity.shape)).astype(np.uint16)


def test_arma21_refit_keeps_fringe_order_when_reaccumulating_steps():
    # 旧版重新累加时丢失共同零点，斜平面的高度误差分成相差一个周期的两簇。
    row, col, frame = np.ogrid[:120, :120, :171]
    height = 3500 + 4*row + 8*col
    delay = 50*frame + 8*np.sin(2*np.pi*.31*frame) - height
    signal = 2048 + 1050*np.exp(-.5*(delay/430)**2)*np.cos(4*np.pi/570*delay + .3)
    cube = np.rint(signal + np.random.default_rng(77).normal(0, 7, signal.shape)).astype(np.uint16)
    result = analyze(cube, .05, D_REFIT)
    error = result["h_prime"] - height[:, :, 0]
    assert np.isfinite(error).all()
    # 仅排除整个视场共用的高度原点，不对两簇分别平移或拟合斜率。
    assert np.max(np.abs(error - np.median(error))) < 10.
    assert result["bridgev2_fit"]["gapPrediction"] is None


def test_arma21_sync_preserves_each_blocks_delay_across_a_gap():
    from app.reconstruction.bridge_centroid.arma_init import _sync_reference_heights

    # 两个波包分别平移 -0.11 和 +0.03 μm。第二块的主条纹是暗纹。
    raw = np.array([[80., 150., 80., 80., 80., 80.],
                    [95., 95., 95., 95., 10., 105.]])
    before = np.array([2.65, 2.70, 2.75, 7.70, 7.75, 7.80])
    after = np.array([2.54, 2.59, 2.64, 7.73, 7.78, 7.83])
    height = np.array([2.68, 7.79])
    synced = _sync_reference_heights(raw, height, before, after)
    np.testing.assert_allclose([2.57, 7.82], synced, atol=1e-12, rtol=0)
    np.testing.assert_allclose([.02, -.04], after[[1, 4]]-synced, atol=1e-12, rtol=0)


def test_arma21_damping_converges_within_original_budget_without_changing_refit():
    assert D_DAMPED in BRIDGE_MODES
    # 固定 19 Hz 分离条纹样例。原求解器会用完 120 次更新，新入口不得改变它的行为。
    y, x, t = np.ogrid[:120, :120, :171]
    height = 1900 + 1.2*y - 1.2*x + 4650*(x >= 60)
    phase = np.random.default_rng(8300).uniform(0, 2*np.pi)
    delay = 50*t + 20*np.sin(2*np.pi*19*t/60 + phase) - height
    signal = 2048 + 1050*np.exp(-.5*(delay/430)**2)*np.cos(4*np.pi/570*delay + .3)
    cube = np.rint(signal + np.random.default_rng(8350).normal(0, 7, signal.shape)).astype(np.uint16)
    damped = analyze(cube, .05, D_DAMPED)
    original = analyze(cube, .05, D_REFIT)
    before, after = original["bridgev2_fit"], damped["bridgev2_fit"]
    assert before["termination"] == "iteration limit" and before["acceptedSteps"] == 120
    assert after["converged"] and 0 < after["acceptedSteps"] < 120
    assert after["gapPrediction"]["model"] == "ARMA(2,1)"
    assert after["gapPrediction"]["ranges"] == before["gapPrediction"]["ranges"]
    for key in ("relativeDropLimit", "scaledUpdateLimit", "consecutiveRequired", "initialArma"):
        assert before[key] == after[key]
    for key in ("bridgev2_initial_positions_um", "bridgev2_initial_spectrum", "bridgev2_step_support"):
        np.testing.assert_array_equal(original[key], damped[key])
    assert after["objective"][-1] < before["objective"][-1]
    assert np.isfinite(damped["h_prime"]).all()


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


def test_unknown_centroid_mode_cannot_silently_run_the_original_algorithm():
    from app.reconstruction.bridge_centroid import reconstruct

    with pytest.raises(ValueError, match="未知重建模式"):
        reconstruct(_scan(True), .05, 10.88, 4095, "manual", None, mode=MODE+"_removed")


def test_constant_motion_predicts_nominal_and_too_few_pairs_raise():
    from app.reconstruction.bridge_centroid.arma import predict_gaps

    z = np.arange(24)*.05
    cores = [np.arange(2, 9), np.arange(14, 21)]
    valid = np.zeros(len(z)-1, dtype=bool)
    valid[2:8] = valid[14:20] = True
    shifted = z.copy()
    shifted[14:] += .12
    rebuilt, pred = predict_gaps(shifted, valid, cores, .05, 2)
    np.testing.assert_allclose(rebuilt, z, atol=1e-12)
    assert pred["sigmaNm"] == 0.
    with pytest.raises(ValueError, match="有效帧间隔不足"):
        predict_gaps(shifted, np.arange(len(valid))<2, cores, .05, 2)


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


def test_method_selector(qtbot, tmp_path):
    from app.gui.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window)
    window.folder_edit.setText(str(tmp_path))
    menu = window.analysis_method
    assert [menu.itemData(i) for i in range(menu.count())] == [
        "normal", "high", "high1g", "high2g", "high2g-new", "high2g-64",
        "gfda", "gfda_1", PEAK, CENTROID, MODE, B, D_REFIT, D_DAMPED, "gfda-metro", "fda",
    ]
    for index in range(menu.count()):
        menu.setCurrentIndex(index)
    menu.setCurrentIndex(menu.findData(MODE))
    assert menu.currentText() == "v8.3.1-重心改进版"
    assert window.fixed_k0.isEnabled()
    for mode, title in [(B, "v8.3.1-重心·暗区ARMA(1,1)"), (D_REFIT, "v8.3.1-重心·ARMA(2,1)重估"),
                        (D_DAMPED, "ARMA(2,1)重估-阻尼更新版")]:
        menu.setCurrentIndex(menu.findData(mode))
        assert menu.currentText() == title
        assert window.fixed_k0.isEnabled()
        assert window._build_params().analysis_method == mode


@pytest.mark.parametrize("mode", [B, D_REFIT, D_DAMPED])
def test_no_gap_skips_refit_and_keeps_the_original_scan_ends(mode):
    assert mode in BRIDGE_MODES
    cube = _scan(False)
    result = analyze(cube, .05, mode, common_k0=10.88)
    assert result["analysis_method"] == mode
    assert not result["bridgev2_bridged"]
    assert result["bridgev2_fit"]["gapPrediction"] is None
    final = np.diff(result["bridgev2_model_positions_um"])
    initial = np.diff(result["bridgev2_initial_positions_um"])
    dark = ~result["bridgev2_step_support"]
    np.testing.assert_allclose(final[dark], initial[dark], atol=1e-12)
    assert "rms" in result["bridgev2_validation"]
    if mode == B:
        before = analyze(cube, .05, MODE, common_k0=10.88)
        for key in ("h_prime", "bridgev2_initial_positions_um", "bridgev2_model_positions_um"):
            np.testing.assert_array_equal(before[key], result[key])
    else:
        assert np.nanmean(result["h_prime"]) == pytest.approx(2363.9781, abs=.05)


@pytest.mark.parametrize("mode,model,expected_nm,height_nm", [
    (B, "ARMA(1,1)", 2544.3653, 4278.6702),
    (D_REFIT, "ARMA(2,1)", 2546.1609, 4251.3632),
])
def test_refit_matches_experiment_and_reaches_height_and_origin(mode, model, expected_nm, height_nm):
    from app.core.result_model import AnalysisResult
    from app.plotting.bridge_panels import ORDER, panel_profiles, panel_status
    from app.reconstruction.bridge_config import gap_summary

    # 与集成前的独立实验对照。D 重估采用逐参考块同步零点后的暗区行程和全场高度均值。
    cube = _scan(True)
    data = analyze(cube, .05, mode, start_um=1.25, common_k0=10.88)
    assert data["bridgev2_bridged"] and data["bridgev2_converged"]
    assert data["analysis_method"] == mode
    fit = data["bridgev2_fit"]
    pred = fit["gapPrediction"]
    assert pred["model"] == model
    assert fit["activeFrames"].size > 0
    a, b = data["bridgev2_islands"]
    i, j = a[-1], b[0]
    assert pred["ranges"] == [(i+1, j+1)]
    assert model in " ".join(gap_summary(fit))
    assert not data["bridgev2_step_support"][i:j].any()
    assert not data["bridgev2_support"][i+1:j].any()
    assert np.isnan(data["scan_step_used_um"][i:j]).all()
    z = data["bridgev2_model_positions_um"]
    init = data["bridgev2_initial_positions_um"]
    delta = np.diff(z)-np.diff(init)
    assert (z[j]-z[i])*1000 == pytest.approx(expected_nm, abs=.05)
    assert np.mean(data["h_prime"]) == pytest.approx(height_nm+1250, abs=.05)
    assert np.any(np.abs(delta[i:j]) > 1e-5)
    np.testing.assert_allclose(0., np.r_[delta[:a[0]], delta[b[-1]:]], atol=1e-12)
    if mode == B:
        old = analyze(cube, .05, MODE, start_um=1.25, common_k0=10.88)
        for key in ("bridgev2_initial_positions_um", "bridgev2_complex_spectrum", "scan_step_used_um"):
            np.testing.assert_allclose(old[key], data[key], equal_nan=True, atol=1e-12)
    else:
        assert len(fit["initialArma"]) == 3
        assert not np.allclose(fit["initialArma"], pred["coefficients"])
    result = AnalysisResult.from_mapping(data)
    assert model in panel_status(result, ORDER)
    predicted = panel_profiles(result, ORDER)[1].curves[-1]
    for edge in range(i, j):
        assert predicted.y[predicted.x == edge+2].item() == pytest.approx(np.diff(z)[edge]*1000, abs=1e-9)


@pytest.mark.parametrize("order", [1, 2])
def test_multiple_gaps_exclude_missing_inputs_and_preserve_all_other_steps(order):
    from app.reconstruction.bridge_centroid.arma import predict_gaps
    from app.reconstruction.bridge_centroid.intervals import accumulate

    cores = [np.arange(3, 13), np.arange(17, 31), np.arange(36, 49)]
    observed = np.zeros(52, bool)
    for core in cores:
        observed[core[:-1]] = True
    observed[5] = False
    gaps = np.r_[12:17, 30:36]
    steps = .05+.009*np.cos(np.arange(52)*1.4)
    steps[7] = -.003
    axis, info = predict_gaps(accumulate(steps), observed, cores, .05, order)
    assert info["ranges"] == [(13, 18), (31, 37)]
    keep = np.ones(52, bool)
    keep[gaps] = False
    np.testing.assert_allclose(steps[keep], np.diff(axis)[keep], atol=1e-13)
    steps[gaps] += .25
    # 缺口内的旧值不参与拟合，观察段内不能估计的间隔也不应被填平。
    again, _ = predict_gaps(accumulate(steps), observed, cores, .05, order)
    np.testing.assert_allclose(np.diff(axis)[gaps], np.diff(again)[gaps], atol=2e-6, rtol=0)


def test_covariance_and_conditional_prediction_against_impulse_response():
    from scipy.signal import lfilter
    from app.reconstruction.bridge_centroid.arma import autocovariance, conditional_map

    for ar, theta in [([.33], .8), ([-.62, -.91], .27)]:
        hr = lfilter([1., -theta], [1., *(-np.asarray(ar))], np.r_[1., np.zeros(2000)])
        expected = np.array([hr[:len(hr)-k]@hr[k:] for k in range(30)])
        gamma = autocovariance(np.asarray(ar), theta, 30)
        np.testing.assert_allclose(expected, gamma, atol=1e-11)
        idx = np.arange(30)
        visible = (idx<10) | (idx>18)
        covariance = expected[abs(np.subtract.outer(idx, idx))]
        y = np.cos(idx[visible])
        oracle = covariance[:, visible] @ np.linalg.solve(covariance[visible][:, visible], y)
        prediction, _ = conditional_map(gamma, visible)
        np.testing.assert_allclose(oracle, prediction@y, atol=1e-11)
