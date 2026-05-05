from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from orion_neural.validation.datasetRecord import DatasetRecord
from orion_neural.validation.modelConfig import ModelConfigV1

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def splitTextToTokens(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.strip())


class MiniTokenizer:
    def __init__(
        self,
        config: ModelConfigV1,
        token_to_id: Mapping[str, int],
        id_to_token: Sequence[str],
    ) -> None:
        if len(id_to_token) != config.vocab_size:
            raise ValueError("id_to_token length must match vocab_size")
        self._config = config
        self._token_to_id: Dict[str, int] = dict(token_to_id)
        self._id_to_token: List[str] = list(id_to_token)

    @property
    def config(self) -> ModelConfigV1:
        return self._config

    @property
    def token_to_id(self) -> Mapping[str, int]:
        return self._token_to_id

    def vocab_tables(self) -> tuple[Dict[str, int], List[str]]:
        return dict(self._token_to_id), list(self._id_to_token)

    def encode(self, text: str) -> List[int]:
        st = self._config.special_tokens
        return [
            self._token_to_id.get(tok, st.unk_id) for tok in splitTextToTokens(text)
        ]

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        st = self._config.special_tokens
        skip = {
            st.pad_id,
            st.unk_id,
            st.bos_id,
            st.eos_id,
        }
        parts: List[str] = []
        for idx in ids:
            if idx < 0 or idx >= len(self._id_to_token):
                continue
            if skip_special and idx in skip:
                continue
            tok = self._id_to_token[idx]
            if tok.startswith("__unused_"):
                continue
            parts.append(tok)
        return " ".join(parts).strip()

    def buildConversationIds(self, record: DatasetRecord) -> List[int]:
        st = self._config.special_tokens
        max_len = self._config.max_positions
        body: List[int] = (
            [st.bos_id]
            + self.encode(record.input)
            + [st.eos_id]
            + self.encode(record.output)
            + [st.eos_id]
        )
        if len(body) > max_len:
            body = body[:max_len]
        return body

    def save(self, path: Path) -> None:
        payload = {
            "version": 1,
            "tokenToId": dict(sorted(self._token_to_id.items(), key=lambda kv: kv[1])),
            "idToToken": list(self._id_to_token),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def load(path: Path, config: ModelConfigV1) -> MiniTokenizer:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return MiniTokenizer._fromVocabDict(raw, config)

    @staticmethod
    def loadFromJsonBytes(data: bytes, config: ModelConfigV1) -> MiniTokenizer:
        raw = json.loads(data.decode("utf-8"))
        return MiniTokenizer._fromVocabDict(raw, config)

    @staticmethod
    def _fromVocabDict(raw: Mapping[str, Any], config: ModelConfigV1) -> MiniTokenizer:
        token_to_id_raw = raw["tokenToId"]
        id_to_token_raw = raw["idToToken"]
        if not isinstance(token_to_id_raw, dict) or not isinstance(id_to_token_raw, list):
            raise ValueError("Invalid vocabulary file")
        token_to_id: Dict[str, int] = {str(k): int(v) for k, v in token_to_id_raw.items()}
        id_to_token: List[str] = [str(x) for x in id_to_token_raw]
        n = len(id_to_token)
        if config.vocab_size != n or config.projection_vocab_dim != n:
            config = replace(config, vocab_size=n, projection_vocab_dim=n)
        return MiniTokenizer(config, token_to_id, id_to_token)
