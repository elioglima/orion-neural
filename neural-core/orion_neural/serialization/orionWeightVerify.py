from __future__ import annotations

from pathlib import Path

import torch

from orion_neural.serialization.orionArchive import readOrionModelFile
from orion_neural.serialization.orionPayload import loadCheckpointStateDict


def verifyOrionAgainstCheckpoint(
    orion_path: Path,
    checkpoint_path: Path,
    key: bytes | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    _header, _cfg, _voc, tensors_orion = readOrionModelFile(orion_path, key=key)
    tensors_ckpt = loadCheckpointStateDict(checkpoint_path)
    keys_o = set(tensors_orion.keys())
    keys_c = set(tensors_ckpt.keys())
    if keys_o != keys_c:
        missing = keys_c - keys_o
        extra = keys_o - keys_c
        raise ValueError(f"state_dict keys differ: missing={missing!r} extra={extra!r}")
    for name in sorted(keys_o):
        a = tensors_orion[name]
        b = tensors_ckpt[name].detach().cpu().to(torch.float32)
        if a.shape != b.shape:
            raise ValueError(f"shape mismatch {name}: {a.shape} vs {b.shape}")
        if not torch.allclose(a, b, rtol=rtol, atol=atol):
            raise ValueError(f"values mismatch: {name}")
