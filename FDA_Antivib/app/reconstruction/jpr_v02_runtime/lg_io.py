"""独立研究数据读入；原始TIFF只读，固定以右移4位的计数为单位。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray
from PIL import Image

FloatArray: TypeAlias = NDArray[np.float64]
Json: TypeAlias = None | bool | int | float | str | list['Json'] | dict[str, 'Json']
ROOT = Path(__file__).resolve().parents[2] / 'output' / 'lg-research-20261021'
RESEARCH = ROOT / 'research'


def write_json(path: Path, value: Json) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def scans() -> list[dict[str, Json]]:
    return json.loads((ROOT / 'logs.json').read_text(encoding='utf-8'))


def read_cube(folder: Path, stride: int = 16, cache: Path | None = None) -> NDArray[np.float32]:
    files = sorted(folder.glob('img_*.tiff'))
    if not files or stride < 1:
        raise RuntimeError('输入扫描为空或空间stride非法')
    with Image.open(files[0]) as image:
        shape = np.asarray(image)[::stride, ::stride].shape + (len(files),)
    cube = (np.lib.format.open_memmap(cache, mode='w+', dtype='float32', shape=shape)
            if cache else np.empty(shape, dtype=np.float32))
    for frame, path in enumerate(files):
        with Image.open(path) as image:
            raw = np.asarray(image)
            if raw.dtype != np.uint16 or raw.shape != (1024, 1280):
                raise RuntimeError(f'非冻结TIFF规格: {path}')
            cube[..., frame] = raw[::stride, ::stride] >> 4
    return cube
