from __future__ import annotations

from collections import Counter
from dataclasses import replace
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

    counter: Counter[str] = Counter()
    for record in records:
        for tok in splitTextToTokens(record.input):
            counter[tok] += 1
        for tok in splitTextToTokens(record.output):
            counter[tok] += 1

    ordered = [t for t, _ in counter.most_common()]

    id_to_token: List[str] = list(_specialTokenStrings())
    token_to_id: Dict[str, int] = {s: i for i, s in enumerate(id_to_token)}

    for tok in ordered:
        if tok in token_to_id:
            continue
        token_to_id[tok] = len(id_to_token)
        id_to_token.append(tok)

    n = len(id_to_token)
    cfg = replace(config, vocab_size=n, projection_vocab_dim=n)
    return MiniTokenizer(cfg, token_to_id, id_to_token)


def mergeMiniTokenizerWithTrainRecords(
    existing: MiniTokenizer,
    train_records: Sequence[DatasetRecord],
) -> MiniTokenizer:
    config = existing.config
    token_to_id, id_to_token = existing.vocab_tables()
    token_to_id = dict(token_to_id)
    id_to_token = list(id_to_token)

    counter: Counter[str] = Counter()
    for record in train_records:
        for tok in splitTextToTokens(record.input):
            if tok not in token_to_id:
                counter[tok] += 1
        for tok in splitTextToTokens(record.output):
            if tok not in token_to_id:
                counter[tok] += 1

    new_ordered = [t for t, _ in counter.most_common()]

    for tok in new_ordered:
        if tok in token_to_id:
            continue
        idx = len(id_to_token)
        token_to_id[tok] = idx
        id_to_token.append(tok)

    n = len(id_to_token)
    cfg = replace(config, vocab_size=n, projection_vocab_dim=n)
    return MiniTokenizer(cfg, token_to_id, id_to_token)


def saveTokenizer(tokenizer: MiniTokenizer, repo_root: Path) -> Path:
    rel = tokenizer.config.vocab_persistence.relative_to.strip("/\\")
    name = tokenizer.config.vocab_persistence.file_name
    path = (repo_root / rel / name).resolve()
    tokenizer.save(path)
    return path
