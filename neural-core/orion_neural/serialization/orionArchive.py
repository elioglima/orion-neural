from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import torch

from orion_neural.serialization.orionCrypto import decryptAes256Gcm, encryptAes256Gcm, loadAesKeyFromEnv
from orion_neural.serialization.orionHeader import (
    ENCRYPTION_AES256GCM_V1,
    FORMAT_VERSION_V1,
    OrionFileHeaderV1,
    packHeaderV1,
    sha256Bytes,
    unpackHeaderV1,
)
from orion_neural.serialization.orionPayload import (
    buildPayloadPlaintext,
    loadCheckpointStateDict,
    parsePayloadPlaintext,
)
from orion_neural.tokenizer.miniTokenizer import MiniTokenizer
from orion_neural.transformer.miniTransformer import MiniTransformerLM
from orion_neural.validation.modelConfig import (
    ModelConfigV1,
    modelConfigV1FromDict,
    modelConfigV1ToJsonDict,
)


def writeOrionModelFile(
    output_path: Path,
    checkpoint_path: Path,
    config_path: Path,
    vocab_path: Path,
    model_id: str,
    key: bytes | None = None,
) -> OrionFileHeaderV1:
    key = key or loadAesKeyFromEnv()
    state_dict = loadCheckpointStateDict(checkpoint_path)
    vocab_json = vocab_path.read_bytes()
    cfg_disk = modelConfigV1FromDict(
        json.loads(config_path.read_text(encoding="utf-8"))
    )
    tok = MiniTokenizer.loadFromJsonBytes(vocab_json, cfg_disk)
    config_json = json.dumps(
        modelConfigV1ToJsonDict(tok.config),
        ensure_ascii=False,
        indent=2,
    ).encode("utf-8")
    plaintext = buildPayloadPlaintext(state_dict, config_json, vocab_json)
    encrypted = encryptAes256Gcm(plaintext, key)
    digest = sha256Bytes(encrypted)
    created = int(time.time())
    header = OrionFileHeaderV1(
        format_version=FORMAT_VERSION_V1,
        model_id=model_id,
        created_at_unix=created,
        encryption=ENCRYPTION_AES256GCM_V1,
        payload_sha256=digest,
        payload_byte_length=len(encrypted),
    )
    header_bytes = packHeaderV1(
        model_id=model_id,
        created_at_unix=created,
        encryption=ENCRYPTION_AES256GCM_V1,
        payload_sha256=digest,
        payload_byte_length=len(encrypted),
        format_version=FORMAT_VERSION_V1,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(header_bytes + encrypted)
    return header


def readOrionModelFile(
    path: Path,
    key: bytes | None = None,
) -> Tuple[OrionFileHeaderV1, bytes, bytes, Dict[str, torch.Tensor]]:
    key = key or loadAesKeyFromEnv()
    raw = path.read_bytes()
    header, header_len = unpackHeaderV1(raw)
    if header.format_version != FORMAT_VERSION_V1:
        raise ValueError(f"unsupported format_version {header.format_version}")
    if header.encryption != ENCRYPTION_AES256GCM_V1:
        raise ValueError(f"unsupported encryption {header.encryption}")
    blob = raw[header_len:]
    if len(blob) != header.payload_byte_length:
        raise ValueError("payload length mismatch")
    if sha256Bytes(blob) != header.payload_sha256:
        raise ValueError("payload checksum mismatch")
    plaintext = decryptAes256Gcm(blob, key)
    config_json, vocab_json, tensors = parsePayloadPlaintext(plaintext)
    return header, config_json, vocab_json, tensors


def loadBundleFromOrion(
    path: Path,
    key: bytes | None = None,
) -> Tuple[MiniTransformerLM, MiniTokenizer, ModelConfigV1, OrionFileHeaderV1]:
    header, cfg_b, voc_b, tensors = readOrionModelFile(path, key=key)
    config = modelConfigV1FromDict(json.loads(cfg_b.decode("utf-8")))
    tokenizer = MiniTokenizer.loadFromJsonBytes(voc_b, config)
    config = tokenizer.config
    model = MiniTransformerLM(config)
    model.load_state_dict(tensors, strict=True)
    model.eval()
    return model, tokenizer, config, header
