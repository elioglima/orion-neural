from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Final, Tuple

HEADER_MAGIC: Final[bytes] = b"ORION\x00\x00\x00"
FORMAT_VERSION_V1: Final[int] = 1
ENCRYPTION_AES256GCM_V1: Final[int] = 1


@dataclass(frozen=True)
class OrionFileHeaderV1:
    format_version: int
    model_id: str
    created_at_unix: int
    encryption: int
    payload_sha256: bytes
    payload_byte_length: int


def packHeaderV1(
    model_id: str,
    created_at_unix: int,
    encryption: int,
    payload_sha256: bytes,
    payload_byte_length: int,
    format_version: int = FORMAT_VERSION_V1,
) -> bytes:
    if len(HEADER_MAGIC) != 8:
        raise ValueError("header magic must be 8 bytes")
    if len(payload_sha256) != 32:
        raise ValueError("payload_sha256 must be 32 bytes")
    mid = model_id.encode("utf-8")
    if len(mid) > 65535:
        raise ValueError("model_id too long")
    parts = [
        HEADER_MAGIC,
        struct.pack("<I", format_version),
        struct.pack("<H", len(mid)),
        mid,
        struct.pack("<Q", created_at_unix),
        struct.pack("<I", encryption),
        payload_sha256,
        struct.pack("<Q", payload_byte_length),
    ]
    return b"".join(parts)


def unpackHeaderV1(data: bytes) -> Tuple[OrionFileHeaderV1, int]:
    if len(data) < 8 + 4 + 2:
        raise ValueError("truncated header")
    if data[:8] != HEADER_MAGIC:
        raise ValueError("invalid magic")
    offset = 8
    format_version = struct.unpack_from("<I", data, offset)[0]
    offset += 4
    id_len = struct.unpack_from("<H", data, offset)[0]
    offset += 2
    if len(data) < offset + id_len + 4 + 32 + 8:
        raise ValueError("truncated header")
    model_id = data[offset : offset + id_len].decode("utf-8")
    offset += id_len
    created_at_unix = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    encryption = struct.unpack_from("<I", data, offset)[0]
    offset += 4
    payload_sha256 = data[offset : offset + 32]
    offset += 32
    payload_byte_length = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    header = OrionFileHeaderV1(
        format_version=format_version,
        model_id=model_id,
        created_at_unix=created_at_unix,
        encryption=encryption,
        payload_sha256=payload_sha256,
        payload_byte_length=payload_byte_length,
    )
    return header, offset


def sha256Bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()
