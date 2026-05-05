from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import Dict, Final, List, Mapping, Tuple

import numpy as np
import torch

PAYLOAD_MAGIC: Final[bytes] = b"ORPY01"
DTYPE_FLOAT32: Final[int] = 1


def buildPayloadPlaintext(
    state_dict: Mapping[str, torch.Tensor],
    config_json: bytes,
    vocab_json: bytes,
) -> bytes:
    buf = io.BytesIO()
    buf.write(PAYLOAD_MAGIC)
    buf.write(struct.pack("<I", len(config_json)))
    buf.write(config_json)
    buf.write(struct.pack("<I", len(vocab_json)))
    buf.write(vocab_json)
    keys = sorted(state_dict.keys())
    buf.write(struct.pack("<I", len(keys)))
    for name in keys:
        tensor = state_dict[name].detach().cpu().to(torch.float32).contiguous()
        arr = tensor.numpy()
        key_b = name.encode("utf-8")
        if len(key_b) > 65535:
            raise ValueError(f"state key too long: {name}")
        buf.write(struct.pack("<H", len(key_b)))
        buf.write(key_b)
        buf.write(struct.pack("<B", DTYPE_FLOAT32))
        shape = arr.shape
        if len(shape) > 255:
            raise ValueError(f"too many dimensions: {name}")
        buf.write(struct.pack("<B", len(shape)))
        for dim in shape:
            buf.write(struct.pack("<Q", int(dim)))
        raw = arr.tobytes(order="C")
        buf.write(struct.pack("<Q", len(raw)))
        buf.write(raw)
    return buf.getvalue()


def parsePayloadPlaintext(data: bytes) -> Tuple[bytes, bytes, Dict[str, torch.Tensor]]:
    if len(data) < len(PAYLOAD_MAGIC) + 4:
        raise ValueError("truncated payload")
    if data[: len(PAYLOAD_MAGIC)] != PAYLOAD_MAGIC:
        raise ValueError("invalid payload magic")
    offset = len(PAYLOAD_MAGIC)
    cfg_len = struct.unpack_from("<I", data, offset)[0]
    offset += 4
    if len(data) < offset + cfg_len + 4:
        raise ValueError("truncated config")
    config_json = bytes(data[offset : offset + cfg_len])
    offset += cfg_len
    voc_len = struct.unpack_from("<I", data, offset)[0]
    offset += 4
    if len(data) < offset + voc_len + 4:
        raise ValueError("truncated vocab")
    vocab_json = bytes(data[offset : offset + voc_len])
    offset += voc_len
    n_tensors = struct.unpack_from("<I", data, offset)[0]
    offset += 4
    out: Dict[str, torch.Tensor] = {}
    for _ in range(n_tensors):
        if len(data) < offset + 2:
            raise ValueError("truncated tensor key")
        kl = struct.unpack_from("<H", data, offset)[0]
        offset += 2
        if len(data) < offset + kl + 1 + 1:
            raise ValueError("truncated tensor header")
        name = data[offset : offset + kl].decode("utf-8")
        offset += kl
        dtype_code = struct.unpack_from("<B", data, offset)[0]
        offset += 1
        if dtype_code != DTYPE_FLOAT32:
            raise ValueError(f"unsupported dtype code {dtype_code}")
        ndim = struct.unpack_from("<B", data, offset)[0]
        offset += 1
        shape: List[int] = []
        for _d in range(ndim):
            if len(data) < offset + 8:
                raise ValueError("truncated shape")
            dim = int(struct.unpack_from("<Q", data, offset)[0])
            offset += 8
            shape.append(dim)
        if len(data) < offset + 8:
            raise ValueError("truncated nbytes")
        nbytes = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        if len(data) < offset + nbytes:
            raise ValueError("truncated tensor body")
        raw = data[offset : offset + nbytes]
        offset += nbytes
        arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        out[name] = torch.from_numpy(arr.copy())
    if offset != len(data):
        raise ValueError("trailing payload bytes")
    return config_json, vocab_json, out


def loadCheckpointStateDict(path: Path) -> Dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state" not in payload:
        raise ValueError("checkpoint missing model_state")
    raw = payload["model_state"]
    return {k: v for k, v in raw.items()}
