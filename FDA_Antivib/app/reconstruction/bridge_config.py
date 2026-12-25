"""BridgeV2 在算法选择、重建和结果导出中使用同一组标识。"""

PEAK = "v8_3_1_bridgev2_peak"
CENTROID = "v8_3_1_bridgev2_centroid"
IMPROVED = "v8_3_1_bridgev2_centroid_improved"
CENTROID_MODES = frozenset((CENTROID, IMPROVED))
BRIDGE_MODES = {
    PEAK: "V8.3.1 BridgeV2 峰值",
    CENTROID: "V8.3.1 BridgeV2 重心",
    IMPROVED: "v8.3.1-重心改进版",
}
