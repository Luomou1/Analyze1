"""仅在LG-JPR调用期间解析冻结运行依赖，结束后恢复调用方的导入路径。"""
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

_LOCK=RLock()
RUNTIME=Path(__file__).with_name('jpr_v02_runtime')


@contextmanager
def runtime_context():
    """原版使用平级模块导入；限制路径作用域且不重写其他目录同名模块。"""
    import sys
    with _LOCK:
        # 冻结核使用平级模块名，拒绝复用其他目录的同名缓存，避免串入另一版算法。
        names=('jpr_v01','lg_io','evaluation_metrics','lg_metrics','raw_global_compiled',
            'raw_global_recovery','phase_direct_recovery','phase_error_diagnostics',
            'raw_joint_phase_refine','raw_phase_branch','raw_signal_qualification')
        for name,module in tuple(sys.modules.items()):
            if name in names or name=='jpr_v02' or name.startswith('jpr_v02.'):
                filename=getattr(module,'__file__',None)
                if filename is None or not Path(filename).resolve().is_relative_to(RUNTIME.resolve()):
                    message=f'LG-JPR同名模块来自其他目录，未覆盖：{name}'
                    raise ValueError(message)
        previous=sys.path.copy()
        sys.path[:0]=[str(RUNTIME),str(RUNTIME/'continuation'),str(RUNTIME/'continuation/acquisition_pair')]
        try:
            yield
        finally:
            sys.path[:]=previous
