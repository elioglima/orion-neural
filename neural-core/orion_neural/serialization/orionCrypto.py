from __future__ import annotations

import base64
import os
from typing import Final

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_ENV_KEY = "ORION_MODEL_AES_KEY"
_NONCE_LEN: Final[int] = 12
_KEY_LEN: Final[int] = 32


def loadAesKeyFromEnv() -> bytes:
    raw = os.environ.get(_ENV_KEY, "").strip()
    if not raw:
        raise ValueError(f"Missing environment variable {_ENV_KEY}")
    if len(raw) == 64:
        try:
            out = bytes.fromhex(raw)
        except ValueError:
            out = b""
        if len(out) == _KEY_LEN:
            return out
    try:
        decoded = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise ValueError("Key must be 64-char hex or standard base64 of 32 bytes") from exc
    if len(decoded) != _KEY_LEN:
        raise ValueError("Base64 key must decode to exactly 32 bytes")
    return decoded


def encryptAes256Gcm(plaintext: bytes, key: bytes) -> bytes:
    if len(key) != _KEY_LEN:
        raise ValueError("AES-256 key must be 32 bytes")
    nonce = os.urandom(_NONCE_LEN)
    aesgcm = AESGCM(key)
    ciphertext = aesgcm.encrypt(nonce, plaintext, None)
    return nonce + ciphertext


def decryptAes256Gcm(blob: bytes, key: bytes) -> bytes:
    if len(key) != _KEY_LEN:
        raise ValueError("AES-256 key must be 32 bytes")
    if len(blob) < _NONCE_LEN + 16:
        raise ValueError("Encrypted blob too short")
    nonce = blob[:_NONCE_LEN]
    ct = blob[_NONCE_LEN:]
    aesgcm = AESGCM(key)
    return aesgcm.decrypt(nonce, ct, None)
