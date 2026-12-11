"""导出空间网格到原图坐标的映射及算法身份，不改变共享矩阵文本格式。"""
import json
import numpy as np


def export_metadata(result, params, output_dir):
    details = {key: value for key, value in result.extras.items() if key.startswith('antivib_')}
    details.update(analysis_method=result.extras.get('analysis_method', params.analysis_method),
                   height_unit='nm', trajectory_unit='um',
                   source_pixel_mapping='source_y = result_y * spatial_stride; source_x = result_x * spatial_stride',
                   spatial_stride=details.get('antivib_spatial_stride', params.antivib_spatial_stride))
    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    path = output_dir/f"{details['analysis_method']}-metadata.json"
    path.write_text(json.dumps(details, ensure_ascii=False, indent=2, default=encode, allow_nan=False), encoding='utf-8')
    return path
