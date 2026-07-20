"""Small reliability helpers shared by the training loops."""

from __future__ import annotations

import os
import shutil

import torch
import torch.distributed as dist


def all_ranks_finite(value: torch.Tensor) -> bool:
    """Return False on every rank if any rank observes a non-finite value."""
    finite = torch.tensor(
        int(bool(torch.isfinite(value.detach()).all().item())),
        dtype=torch.int32,
        device=value.device,
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    return bool(finite.item())


def atomic_torch_save(state: dict, path: str) -> None:
    """Write a checkpoint completely before making it visible as ``path``."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary_path = os.path.join(
        directory, f'.{os.path.basename(path)}.tmp.{os.getpid()}'
    )
    try:
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def preserve_legacy_best(path: str, logger) -> None:
    """Keep an old best checkpoint before legacy resume starts overwriting it."""
    if not os.path.isfile(path):
        return
    backup_path = f'{path}.legacy-backup'
    if os.path.exists(backup_path):
        return
    temporary_path = f'{backup_path}.tmp.{os.getpid()}'
    try:
        shutil.copy2(path, temporary_path)
        os.replace(temporary_path, backup_path)
        logger.warning(
            'Legacy checkpoint has no best validation loss; preserved the previous '
            'best model at %s', backup_path,
        )
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
