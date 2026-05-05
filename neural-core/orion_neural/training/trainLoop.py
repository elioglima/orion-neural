from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, TextIO

import torch
import torch.nn.functional as F

from orion_neural.tokenizer.miniTokenizer import MiniTokenizer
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
    batch_preview_tokenizer: Optional[MiniTokenizer] = None,
    batch_preview_steps: Optional[Set[int]] = None,
    stream_log_path: Optional[Path] = None,
    stream_log_every: int = 1,
    stream_log_tokenizer: Optional[MiniTokenizer] = None,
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
        "bestValLoss": None,
        "stoppedEpoch": None,
        "earlyStop": False,
    }

    global_step = 0
    rng = random.Random(config.training_split.seed)
    best_val = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    patience_left = hp.early_stopping_patience

    stream_out: Optional[TextIO] = None
    stream_every = max(1, int(stream_log_every))
    omit_stream_tokens = os.environ.get("ORION_TRAIN_STREAM_OMIT_TOKENS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    try:
        max_stream_toks = 256
        try:
            max_stream_toks = max(1, int(os.environ.get("ORION_TRAIN_STREAM_MAX_TOKENS", "256").strip()))
        except ValueError:
            max_stream_toks = 256

        if stream_log_path is not None:
            stream_log_path.parent.mkdir(parents=True, exist_ok=True)
            stream_out = stream_log_path.open("a", encoding="utf-8")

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

                if (
                    batch_preview_steps
                    and batch_preview_tokenizer
                    and global_step in batch_preview_steps
                    and chunk
                ):
                    raw = batch_preview_tokenizer.decode(chunk[0], skip_special=True)
                    one_line = " ".join(raw.split())
                    try:
                        max_c = max(50, int(os.environ.get("ORION_BATCH_PREVIEW_MAX_CHARS", "500").strip()))
                    except ValueError:
                        max_c = 500
                    if len(one_line) > max_c:
                        one_line = one_line[:max_c] + "..."
                    print(
                        f"batch_preview step={global_step} epoch={epoch} "
                        f"batch_index={batch_index} batch_size={len(chunk)} "
                        f"first_sequence_tokens={len(chunk[0])} text={one_line}"
                    )

                if hp.log_interval_steps > 0 and global_step % hp.log_interval_steps == 0:
                    avg = epoch_loss_sum / max(epoch_steps, 1)
                    print(f"step={global_step} epoch={epoch} loss={avg:.4f}")

                if (
                    stream_out is not None
                    and stream_log_tokenizer is not None
                    and chunk
                    and global_step % stream_every == 0
                ):
                    raw_msg = stream_log_tokenizer.decode(chunk[0], skip_special=True)
                    row: Dict[str, Any] = {
                        "step": global_step,
                        "epoch": epoch,
                        "message": " ".join(raw_msg.split()),
                    }
                    if not omit_stream_tokens:
                        seq0 = list(chunk[0])
                        if len(seq0) > max_stream_toks:
                            row["token"] = seq0[:max_stream_toks]
                            row["token_truncated"] = True
                        else:
                            row["token"] = seq0
                    stream_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream_out.flush()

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

            if val_loss is not None:
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    patience_left = hp.early_stopping_patience
                elif hp.early_stopping_patience > 0:
                    patience_left -= 1
                    if patience_left <= 0:
                        metrics["earlyStop"] = True
                        metrics["stoppedEpoch"] = epoch
                        print(
                            f"early_stop epoch={epoch} best_val_loss={best_val:.4f} "
                            f"patience={hp.early_stopping_patience}"
                        )
                        break

    finally:
        if stream_out is not None:
            stream_out.close()

    run_dir.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        metrics["bestValLoss"] = best_val
        model.load_state_dict({k: t.to(device) for k, t in best_state.items()})
        print(f"checkpoint_select=best_val_loss={best_val:.4f}")
    else:
        print("checkpoint_select=last_epoch (no val_loss)")

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    checkpoint = {
        "model_state": model.state_dict(),
        "model_version": config.model_version,
    }
    torch.save(checkpoint, run_dir / "checkpoint.pt")

    return metrics
