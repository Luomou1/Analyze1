"""读取一轮原始 TIFF，写出原生高度图和本轮拟合结果。"""
import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def run(folder, dest, step, workers):
    import numpy as np
    from numba import set_num_threads
    from .api import reconstruct
    from .raw import read_cube
    from .validation import prediction_score

    if dest.exists():
        raise FileExistsError(dest)
    set_num_threads(1)
    start = perf_counter()
    raw = read_cube(folder)
    result = reconstruct(raw, step, workers=workers)
    elapsed = perf_counter() - start
    height = result.height_um
    if height.shape != raw.shape[:2] or not np.isfinite(height).all():
        raise ValueError('全图像素缺测')
    score = prediction_score(raw, result.clock, step, witness=True)
    record = dict(mode='count-selected', source=str(folder.resolve()), shape=list(raw.shape),
                  pixels=height.size, seconds=elapsed, stage_seconds=result.seconds,
                  raw_prediction=score, calibration=result.calibration)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        output = Path(temp) / 'result'
        output.mkdir()
        np.save(output / 'height_um.npy', height)
        np.savez_compressed(output / 'clock.npz', **asdict(result.clock))
        (output / 'result.json').write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf8')
        output.rename(dest)


if __name__ == '__main__':
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    parser = argparse.ArgumentParser(description='SPECTRA-F V4 单轮全图重建')
    parser.add_argument('round', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--step-um', type=float, default=.05)
    parser.add_argument('--mode', choices=('count-selected',), help=argparse.SUPPRESS)
    args = parser.parse_args()
    run(args.round, args.output, args.step_um, args.workers)
