from __future__ import annotations

import json
import math
import random
import shutil
from datetime import datetime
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
    if not items:
        return [], []
    if len(items) == 1:
        return items, []
    rng = random.Random(seed)
    rng.shuffle(items)
    cut = int(math.floor(len(items) * train_ratio))
    cut = max(1, min(cut, len(items) - 1))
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


def loadAllApprovedDatasetRecords(repo_root: Path, config: ModelConfigV1) -> List[DatasetRecord]:
    approved_dir = resolvePath(repo_root, config.paths.datasets_approved)
    if not approved_dir.is_dir():
        raise FileNotFoundError(f"Approved datasets directory missing: {approved_dir}")
    paths = sorted(approved_dir.glob("*.jsonl"))
    if not paths:
        raise RuntimeError(
            f"No .jsonl files in {approved_dir}. Add approved datasets before training on all."
        )
    merged: List[DatasetRecord] = []
    for path in paths:
        merged.extend(loadDatasetRecords(path, config))
    if not merged:
        raise RuntimeError(
            f"No usable records after loading approved files in {approved_dir} (check approved flags and schema)."
        )
    return merged


def loadApprovedAllPlusPendingRecords(repo_root: Path, config: ModelConfigV1) -> List[DatasetRecord]:
    merged = loadAllApprovedDatasetRecords(repo_root, config)
    pending_dir = resolvePath(repo_root, config.paths.datasets_pending)
    if not pending_dir.is_dir():
        return merged
    pending_paths = sorted(pending_dir.glob("*.jsonl"))
    for path in pending_paths:
        merged.extend(loadDatasetRecords(path, config))
    if not merged:
        raise RuntimeError(
            "No usable records after merging approved and pending (check approved flags and schema)."
        )
    return merged


def loadPendingDatasetRecords(repo_root: Path, config: ModelConfigV1) -> List[DatasetRecord]:
    pending_dir = resolvePath(repo_root, config.paths.datasets_pending)
    if not pending_dir.is_dir():
        raise FileNotFoundError(f"Pending datasets directory missing: {pending_dir}")
    paths = sorted(pending_dir.glob("*.jsonl"))
    if not paths:
        raise RuntimeError(
            f"No .jsonl files in {pending_dir} (use the directory root only, no subfolders). Add JSONL files, then train with --from-pending."
        )
    merged: List[DatasetRecord] = []
    for path in paths:
        merged.extend(loadDatasetRecords(path, config))
    if not merged:
        raise RuntimeError(
            f"No usable records after loading pending files in {pending_dir} (check approved flags and schema)."
        )
    return merged


def movePendingJsonlToApproved(
    repo_root: Path,
    config: ModelConfigV1,
    *,
    replace_existing: bool = False,
) -> List[Path]:
    pending_dir = resolvePath(repo_root, config.paths.datasets_pending)
    approved_dir = resolvePath(repo_root, config.paths.datasets_approved)
    approved_dir.mkdir(parents=True, exist_ok=True)
    moved: List[Path] = []
    for path in sorted(pending_dir.glob("*.jsonl")):
        dest = approved_dir / path.name
        if dest.exists() and not replace_existing:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest = approved_dir / f"{path.stem}_{stamp}{path.suffix}"
        shutil.move(str(path), str(dest))
        moved.append(dest)
    return moved
