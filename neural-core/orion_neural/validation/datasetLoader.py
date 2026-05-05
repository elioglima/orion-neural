from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

from orion_neural.validation.datasetRecord import DatasetRecord, parseDatasetRecord
from orion_neural.validation.modelConfig import ModelConfigV1
from orion_neural.validation.storagePaths import resolvePath


def iterDatasetRecords(
    jsonl_path: Path,
    config: ModelConfigV1,
) -> Iterator[DatasetRecord]:
    with jsonl_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload: Dict[str, Any] = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {jsonl_path}:{line_number}") from exc

            record = parseDatasetRecord(payload)

            if record.approved is False and config.dataset_loader.skip_when_approved_false:
                continue

            if record.approved is None and not config.dataset_loader.assume_approved_when_missing:
                continue

            yield record


def loadDatasetRecords(jsonl_path: Path, config: ModelConfigV1) -> List[DatasetRecord]:
    return list(iterDatasetRecords(jsonl_path, config))


def batchRecords(
    records: Sequence[DatasetRecord],
    batch_size: int,
) -> Iterator[List[DatasetRecord]]:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    batch: List[DatasetRecord] = []
    for item in records:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def trainValSplit(
    records: Sequence[DatasetRecord],
    train_ratio: float,
    seed: int,
) -> Tuple[List[DatasetRecord], List[DatasetRecord]]:
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be between 0 and 1 exclusive")
    items = list(records)
    rng = random.Random(seed)
    rng.shuffle(items)
    cut = int(math.floor(len(items) * train_ratio))
    train = items[:cut]
    val = items[cut:]
    return train, val


def loadApprovedDataset(
    repo_root: Path,
    config: ModelConfigV1,
    jsonl_name: str,
) -> List[DatasetRecord]:
    approved_dir = resolvePath(repo_root, config.paths.datasets_approved)
    path = approved_dir / jsonl_name
    return loadDatasetRecords(path, config)
