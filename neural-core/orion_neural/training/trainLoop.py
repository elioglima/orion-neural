from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from orion_neural.training.sequenceCollator import padBatch, truncateSequences
from orion_neural.transformer.miniTransformer import MiniTransformerLM
from orion_neural.validation.modelConfig import ModelConfigV1


def forwardLanguageModelLoss(
    model: MiniTransformerLM,
    batch_ids: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    logits = model(batch_ids)
    head = logits[:, :-1, :].contiguous()
    labels = batch_ids[:, 1:].contiguous()
    return F.cross_entropy(
        head.reshape(-1, head.size(-1)),
        labels.reshape(-1),
        ignore_index=pad_id,
    )


def evaluateLoss(
    model: MiniTransformerLM,
    sequences: Sequence[Sequence[int]],
    config: ModelConfigV1,
    device: torch.device,
    batch_size: int,
) -> Optional[float]:
    model.eval()
    st = config.special_tokens
    seqs = truncateSequences(sequences, config.max_positions)
    if not seqs:
        return None
    losses: List[float] = []
    with torch.no_grad():
        for start in range(0, len(seqs), batch_size):
            chunk = seqs[start : start + batch_size]
            batch = padBatch(chunk, st.pad_id).to(device)
            loss = forwardLanguageModelLoss(model, batch, st.pad_id)
            losses.append(float(loss.item()))
    model.train()
    return float(sum(losses) / max(len(losses), 1))


def trainMiniLm(
    model: MiniTransformerLM,
    train_sequences: Sequence[Sequence[int]],
    val_sequences: Sequence[Sequence[int]],
    config: ModelConfigV1,
    device: torch.device,
    run_dir: Path,
) -> Dict[str, Any]:
    hp = config.training_hyperparams
    st = config.special_tokens
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=hp.learning_rate,
        weight_decay=hp.weight_decay,
    )
    model.train()

    train_seqs = truncateSequences(list(train_sequences), config.max_positions)
    val_seqs = truncateSequences(list(val_sequences), config.max_positions)
    if not train_seqs:
        raise RuntimeError("train_sequences is empty")

    metrics: Dict[str, Any] = {
        "epochs": [],
        "trainLoss": [],
        "valLoss": [],
        "steps": 0,
    }

    global_step = 0
    rng = random.Random(config.training_split.seed)

    for epoch in range(hp.epochs):
        rng.shuffle(train_seqs)
        epoch_loss_sum = 0.0
        epoch_steps = 0
        total_batches = max(1, math.ceil(len(train_seqs) / hp.batch_size))

        for batch_index in range(total_batches):
            start = batch_index * hp.batch_size
            chunk = train_seqs[start : start + hp.batch_size]
            if not chunk:
                continue
            batch = padBatch(chunk, st.pad_id).to(device)
            loss = forwardLanguageModelLoss(model, batch, st.pad_id)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip_norm)
            optimizer.step()

            global_step += 1
            epoch_loss_sum += float(loss.item())
            epoch_steps += 1
            metrics["steps"] = global_step

            if hp.log_interval_steps > 0 and global_step % hp.log_interval_steps == 0:
                avg = epoch_loss_sum / max(epoch_steps, 1)
                print(f"step={global_step} epoch={epoch} loss={avg:.4f}")

        train_loss_epoch = epoch_loss_sum / max(epoch_steps, 1)
        val_loss = evaluateLoss(
            model,
            val_seqs,
            config,
            device,
            hp.batch_size,
        )

        metrics["epochs"].append(epoch)
        metrics["trainLoss"].append(train_loss_epoch)
        metrics["valLoss"].append(val_loss)

        val_display = f"{val_loss:.4f}" if val_loss is not None else "n/a"
        print(
            f"epoch={epoch} train_loss={train_loss_epoch:.4f} val_loss={val_display}",
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    checkpoint = {
        "model_state": model.state_dict(),
        "model_version": config.model_version,
    }
    torch.save(checkpoint, run_dir / "checkpoint.pt")

    return metrics
