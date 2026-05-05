from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch

from orion_neural.transformer.miniTransformer import MiniTransformerLM


def _finalValLoss(metrics_path: Path) -> Optional[float]:
    try:
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    losses = data.get("valLoss")
    if not isinstance(losses, list) or not losses:
        return None
    last = losses[-1]
    return float(last) if isinstance(last, (int, float)) else None


def selectBestTrainingRunDir(training_root: Path) -> Optional[Path]:
    best_dir: Optional[Path] = None
    best_loss = float("inf")
    for run_dir in sorted(training_root.glob("run_*")):
        if not run_dir.is_dir():
            continue
        ckpt = run_dir / "checkpoint.pt"
        metrics = run_dir / "metrics.json"
        if not ckpt.is_file() or not metrics.is_file():
            continue
        loss = _finalValLoss(metrics)
        if loss is None:
            continue
        better = False
        if best_dir is None:
            better = True
        elif loss < best_loss:
            better = True
        elif loss == best_loss and run_dir.name > best_dir.name:
            better = True
        if better:
            best_loss = loss
            best_dir = run_dir
    return best_dir


def resolveWarmStartCheckpointPath(repo_root: Path) -> Optional[Path]:
    marker = repo_root / "storage" / "models" / "active" / "promptCheckpoint.txt"
    if marker.is_file():
        raw = marker.read_text(encoding="utf-8").strip()
        line = raw.splitlines()[0].strip() if raw else ""
        if line:
            p = Path(line)
            if p.is_file():
                return p.resolve()
    training = repo_root / "storage" / "models" / "training"
    best = selectBestTrainingRunDir(training)
    if best is not None:
        ckpt = best / "checkpoint.pt"
        if ckpt.is_file():
            return ckpt.resolve()
    return None


def applyCheckpointWarmStart(
    model: MiniTransformerLM,
    ckpt_path: Path,
    device: torch.device,
) -> str:
    blob = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state: Mapping[str, Any] = blob.get("model_state", {})
    if not isinstance(state, dict) or not state:
        return "skipped_invalid_payload"

    dst_sd = model.state_dict()
    src_sd: Dict[str, torch.Tensor] = {
        k: v for k, v in state.items() if isinstance(v, torch.Tensor)
    }

    for k in dst_sd:
        if k not in src_sd:
            raise ValueError(f"Checkpoint missing tensor required by model: {k}")

    emb_k = "embedding.weight"
    head_k = "lm_head.weight"
    old_vocab = int(src_sd[emb_k].shape[0])
    new_vocab = int(dst_sd[emb_k].shape[0])

    if old_vocab > new_vocab:
        raise ValueError(
            f"Checkpoint vocab_size {old_vocab} exceeds current model {new_vocab}"
        )

    copied: list[str] = []
    mismatched: list[str] = []
    vocab_rows_added = max(0, new_vocab - old_vocab)

    with torch.no_grad():
        for k in dst_sd:
            src = src_sd[k]
            tgt = dst_sd[k]
            if src.shape == tgt.shape:
                tgt.copy_(src)
                copied.append(k)
                continue
            if k == emb_k and src.shape[1] == tgt.shape[1] and old_vocab <= new_vocab:
                tgt[:old_vocab].copy_(src)
                copied.append(k)
                continue
            if k == head_k and src.shape[1] == tgt.shape[1] and old_vocab <= new_vocab:
                tgt[:old_vocab].copy_(src)
                copied.append(k)
                continue
            mismatched.append(f"{k}({tuple(src.shape)}->{tuple(tgt.shape)})")

    if mismatched:
        raise ValueError("Checkpoint incompatible with current model: " + ", ".join(mismatched))

    parts = [f"loaded_keys={len(copied)}"]
    if vocab_rows_added > 0:
        parts.append(f"new_token_rows_random_init={vocab_rows_added}")
    return "ok " + " ".join(parts)
