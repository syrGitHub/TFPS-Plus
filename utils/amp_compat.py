"""兼容旧版 Python 和 PyTorch 的 autocast。"""
from contextlib import contextmanager
import torch


@contextmanager
def _no_autocast():
    yield


def autocast_context(device_type, enabled=False):
    # 新版 PyTorch
    unified = getattr(torch, 'autocast', None)
    if unified is not None:
        return unified(
            device_type=device_type,
            enabled=enabled
        )

    # PyTorch 1.9 的 CUDA AMP 接口
    if device_type == 'cuda':
        return torch.cuda.amp.autocast(enabled=enabled)

    # CPU 不启用混合精度
    if not enabled:
        return _no_autocast()

    raise RuntimeError(
        'This PyTorch version does not support autocast on '
        + device_type
    )