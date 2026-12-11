"""从连续编号的无损单通道图像读取高位对齐的 12 位计数。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import numpy as np
from PIL import Image


def read_cube(folder: Path, workers: int = 4):
    indexed = sorted((int(p.stem.split('_')[-1]), p) for p in folder.iterdir()
                     if p.suffix.lower() in {'.tif', '.tiff', '.png'}
                     and re.fullmatch(r'img_\d+', p.stem, flags=re.IGNORECASE))
    if not indexed or indexed[0][0] not in (0, 1):
        raise ValueError(f'请选择从 img_0000 或 img_0001 开始的单轮 Mono12 TIFF/PNG 序列：{folder}')
    first, first_path = indexed[0]
    with Image.open(first_path) as source:
        w, h = source.size
    stack = np.empty((len(indexed), h, w), np.uint16)

    def decode(item):
        i, (number, path) = item
        if number != first + i:
            raise ValueError(f'采集帧重复或缺失：{path}')
        with Image.open(path) as source:
            frame = np.asarray(source)
            if (source.n_frames != 1 or frame.shape != (h, w) or frame.dtype != np.uint16
                    or np.any(frame & 15)):
                raise ValueError(f'帧尺寸、位深或 Mono12 高位对齐校验失败：{path}')
            np.right_shift(frame, 4, out=stack[i])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(decode, enumerate(indexed)))
    return np.moveaxis(stack, 0, -1)
