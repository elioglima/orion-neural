from __future__ import annotations

from typing import List, Sequence

import torch

from orion_neural.tokenizer.miniTokenizer import MiniTokenizer
from orion_neural.validation.datasetRecord import DatasetRecord


def recordsToTrainingSequences(
    records: Sequence[DatasetRecord],
    tokenizer: MiniTokenizer,
) -> List[List[int]]:
    sequences: List[List[int]] = []
    for record in records:
        seq = tokenizer.buildConversationIds(record)
        if len(seq) >= 2:
            sequences.append(seq)
    return sequences


def padBatch(sequences: Sequence[Sequence[int]], pad_id: int) -> torch.Tensor:
    if not sequences:
        raise ValueError("Empty batch")
    max_len = max(len(s) for s in sequences)
    rows = torch.full((len(sequences), max_len), pad_id, dtype=torch.long)
    for i, seq in enumerate(sequences):
        length = min(len(seq), max_len)
        if length > 0:
            rows[i, :length] = torch.tensor(seq[:length], dtype=torch.long)
    return rows


def truncateSequences(
    sequences: Sequence[Sequence[int]],
    max_positions: int,
) -> List[List[int]]:
    out: List[List[int]] = []
    for seq in sequences:
        if len(seq) > max_positions:
            out.append(list(seq[:max_positions]))
        else:
            out.append(list(seq))
    return out
