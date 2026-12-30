"""BridgeV2 在算法选择、重建和结果导出中使用同一组标识。"""

PEAK = "v8_3_1_bridgev2_peak"
CENTROID = "v8_3_1_bridgev2_centroid"
IMPROVED = "v8_3_1_bridgev2_centroid_improved"
ARMA11 = "v8_3_1_bridgev2_centroid_arma11"
ARMA21_REFIT = "v8_3_1_bridgev2_centroid_arma21_refit"
ARMA21_REFIT_DAMPED = "v8_3_1_bridgev2_centroid_arma21_refit_damped"
ARMA_ORDERS = {ARMA11: 1, ARMA21_REFIT: 2, ARMA21_REFIT_DAMPED: 2}
INTERVAL_MODES = frozenset((IMPROVED, *ARMA_ORDERS))
CENTROID_MODES = INTERVAL_MODES | {CENTROID}
BRIDGE_MODES = {
    PEAK: "V8.3.1 BridgeV2 峰值",
    CENTROID: "V8.3.1 BridgeV2 重心",
    IMPROVED: "v8.3.1-重心改进版",
    ARMA11: "v8.3.1-重心·暗区ARMA(1,1)",
    ARMA21_REFIT: "v8.3.1-重心·ARMA(2,1)重估",
    ARMA21_REFIT_DAMPED: "ARMA(2,1)重估-阻尼更新版",
}


def gap_summary(fit):
    """仅在实际出现内部暗区时报告预测结果，帧号从 1 开始。"""
    if "gapPrediction" not in fit:
        return []
    gap = fit["gapPrediction"]
    if gap is None:
        return ["未检出内部暗区，跳过暗区预测。"]
    action = "重估" if "initialArma" in fit else "估计"
    values = gap["coefficients"]
    labels = ("φ1", "φ2", "θ") if len(values) == 3 else ("φ1", "θ")
    coef = "，".join(f"{label}={v:.5f}" for label, v in zip(labels, values, strict=True))
    lines = [f"用最终有效步长{action} {gap['model']} 系数（{coef}）。暗区位移无独立观测。"]
    for start, stop in gap["ranges"]:
        lines.append(f"第 {start}–{stop} 帧之间共 {stop-start} 个间隔由模型预测，含两侧交界。")
    return lines
