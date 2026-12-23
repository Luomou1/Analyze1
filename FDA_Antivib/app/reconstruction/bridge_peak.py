"""只供 BridgeV2 峰值版使用的 MATLAB 入口。"""
from pathlib import Path
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat, savemat

from app.reconstruction.bridge_config import BRIDGE_MODES, PEAK
from app.runtime_paths import resource_path

# 子进程只执行固定脚本。用户路径和数值均不拼入 MATLAB 代码。
_BATCH = """try
    workDir=getenv('FDA_BRIDGEV2_WORK');
    cfg=load(fullfile(workDir,'request.mat'));
    fid=fopen(fullfile(workDir,'counts.bin'),'r','ieee-le');
    assert(fid>=0,'bridgev2:Read','Cannot open intensity data.');
    [data,count]=fread(fid,prod(cfg.dims),'*single');
    fclose(fid);
    assert(count==prod(cfg.dims),'bridgev2:Read','Incomplete intensity data.');
    % NumPy 按行存储，最内层是帧。恢复为 MATLAB 的行、列、帧。
    cube=permute(reshape(data,fliplr(cfg.dims)),[3,2,1]);
    clear data
    [h,z,d]=v8_3_1_bridgev2_peak(cube,cfg.stepNm,cfg.k0,cfg.intensityMode);
    save(fullfile(workDir,'answer.mat'),'h','z','d','-v6');
catch err
    fid=fopen(fullfile(workDir,'error.txt'),'w','n','UTF-8');
    if fid>=0, fprintf(fid,'%s %s',err.identifier,err.message); fclose(fid); end
    rethrow(err)
end
"""


def _kernel_path(mode) -> Path:
    if mode != PEAK:
        raise ValueError("MATLAB 适配器仅接受 BridgeV2 峰值版。")
    kernel = mode + ".m"
    if getattr(sys, "frozen", False):
        return resource_path("assets/" + kernel)
    return Path(__file__).resolve().parents[3] / "探索" / kernel


def run_peak_matlab(data, step_um, k0, maximum, mode):
    matlab = shutil.which("matlab")
    if not matlab:
        raise RuntimeError("BridgeV2 峰值版需要本机 MATLAB，请确认命令行可运行 matlab -batch。")
    kernel = _kernel_path(mode)
    if not kernel.is_file():
        raise FileNotFoundError(f"缺少 BridgeV2 核心文件 {kernel}")
    with TemporaryDirectory(prefix="fda_bridgev2_") as folder:
        root = Path(folder)
        shutil.copyfile(kernel, root / kernel.name)
        (root / "bridgev2_batch.m").write_text(_BATCH, encoding="utf-8")
        savemat(root / "request.mat", {
            "dims": np.asarray(data.shape, dtype=np.float64),
            "stepNm": float(step_um) * 1000.0,
            "k0": k0,
            "intensityMode": "counts12" if maximum == 4095 else "counts8",
        })
        data.astype("<f4", copy=False).tofile(root / "counts.bin")
        # Windows 下 MATLAB 辅助进程可能比批处理存活更久。工作目录固定在程序目录，
        # 只通过子进程环境传输临时路径，避免辅助进程锁住本次数据目录。
        completed = subprocess.run(
            [matlab, "-batch", "addpath(getenv('FDA_BRIDGEV2_WORK'),'-begin'); bridgev2_batch"],
            cwd=Path(matlab).parent, env=dict(os.environ, FDA_BRIDGEV2_WORK=str(root)),
            capture_output=True, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode or not (root / "answer.mat").is_file():
            error = root / "error.txt"
            message = (error.read_text(encoding="utf-8") if error.is_file()
                       else (completed.stderr or completed.stdout).decode(errors="replace")[-1200:])
            raise RuntimeError(f"{BRIDGE_MODES[mode]} 运行失败（MATLAB 退出码 {completed.returncode}）{message}")
        return loadmat(root / "answer.mat", simplify_cells=True)
