"""BridgeV2 在算法选择、重建和结果导出中使用同一组标识。"""

PEAK = "v8_3_1_bridgev2_peak"
CENTROID = "v8_3_1_bridgev2_centroid"
IMPROVED = "v8_3_1_bridgev2_centroid_improved"
CONSTRAINED = "v8_3_1_bridgev2_centroid_constrained"
INTERVAL_MODES = frozenset((IMPROVED, CONSTRAINED))
CENTROID_MODES = INTERVAL_MODES | {CENTROID}
BRIDGE_MODES = {
    PEAK: "V8.3.1 BridgeV2 峰值",
    CENTROID: "V8.3.1 BridgeV2 重心",
    IMPROVED: "v8.3.1-重心改进版",
    CONSTRAINED: "v8.3.1-重心改进约束版",
}


def gap_summary(fit):
    """日志和诊断摘要使用原始帧号，暗区的共同增量仍属于预测。"""
    gaps = fit.get("gapConstraints")
    if gaps is None:
        return []
    if not gaps:
        return ["未检出独立条纹段之间的暗区，沿用重心改进版。"]
    return [
        f"第 {g['firstFrame']}–{g['lastFrame']} 帧跨暗区严格约束，"
        f"{g['count']} 个预测间隔各调整 {g['adjustmentNm']:+.3f} nm，"
        f"加权累计位移 {g['targetNm']:.3f} nm。"
        for g in gaps
    ]
