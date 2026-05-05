from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

from orion_neural.tokenizer.miniTokenizer import MiniTokenizer, splitTextToTokens
from orion_neural.validation.datasetRecord import DatasetRecord
from orion_neural.validation.modelConfig import ModelConfigV1


def _specialTokenStrings() -> List[str]:
    return ["__pad__", "__unk__", "__bos__", "__eos__"]


def buildMiniTokenizerFromRecords(
    records: Sequence[DatasetRecord],
    config: ModelConfigV1,
) -> MiniTokenizer:
    st = config.special_tokens
    if st.reserved_count != len(_specialTokenStrings()):
        raise ValueError("reservedCount must match built-in special token list")
    if st.first_user_token_id != st.reserved_count:
        raise ValueError("first_user_token_id must equal reservedCount for compact layout")
    first = st.first_user_token_id
    max_user_slots = config.vocab_size - first
    if max_user_slots < 1:
        raise ValueError("vocab_size too small for user tokens")

    counter: Counter[str] = Counter()
    for record in records:
        for tok in splitTextToTokens(record.input):
            counter[tok] += 1
        for tok in splitTextToTokens(record.output):
            counter[tok] += 1

    most_common = counter.most_common(max_user_slots)
    token_to_id: Dict[str, int] = {}
    id_to_token: List[str] = [""] * config.vocab_size

    for idx, sym in enumerate(_specialTokenStrings()):
        token_to_id[sym] = idx
        id_to_token[idx] = sym

    next_id = first
    for tok, _freq in most_common:
        if next_id >= config.vocab_size:
            break
        if tok in token_to_id:
            continue
        token_to_id[tok] = next_id
        id_to_token[next_id] = tok
        next_id += 1

    for idx in range(config.vocab_size):
        if id_to_token[idx] == "":
            sym = f"__unused_{idx}__"
            token_to_id[sym] = idx
            id_to_token[idx] = sym

    return MiniTokenizer(config, token_to_id, id_to_token)


def saveTokenizer(tokenizer: MiniTokenizer, repo_root: Path) -> Path:
    rel = tokenizer.config.vocab_persistence.relative_to.strip("/\\")
    name = tokenizer.config.vocab_persistence.file_name
    path = (repo_root / rel / name).resolve()
    tokenizer.save(path)
    return path
