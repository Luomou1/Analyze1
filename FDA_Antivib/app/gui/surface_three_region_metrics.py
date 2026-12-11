"""三区结果的界面说明。"""
from app.core.surface_three_regions import ThreeRegionReport


def three_region_metric_lines(report: ThreeRegionReport) -> list[str]:
    """测高使用 A、B 的共同平面，平台纹理指标分别相对各区域均值。"""
    a, b, c = report.measurement.coefficients
    lines = [
        f'三区台阶高度：{report.measurement.step_height:.6f} nm（C 相对 A、B 联合参考面）',
        f'联合参考面：z = {a:.9g} x + {b:.9g} y + {c:.9g}（nm，全图像素坐标）',
        '平台 Sa/Sq 相对各区域校正后的均值计算。',
    ]
    for name, region in (('参考区 A', report.region_a), ('参考区 B', report.region_b), ('测量区 C', report.region_c)):
        lines.extend([
            f'{name}校正后平均高度：{region.mean:.6f} nm',
            f'{name} Sa：{region.sa:.6f} nm', f'{name} Sq：{region.sq:.6f} nm',
            f'{name} PV：{region.pv:.6f} nm',
            f'{name}有效实测点：{region.valid_count}（{region.valid_ratio:.2%}）',
        ])
    return lines
