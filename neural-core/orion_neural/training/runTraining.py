from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch

from orion_neural.tokenizer.miniTokenizer import MiniTokenizer
from orion_neural.tokenizer.vocabularyBuilder import (
    buildMiniTokenizerFromRecords,
    mergeMiniTokenizerWithTrainRecords,
    saveTokenizer,
)
from orion_neural.training.checkpointWarmStart import (
    applyCheckpointWarmStart,
    resolveWarmStartCheckpointPath,
)
from orion_neural.training.sequenceCollator import recordsToTrainingSequences
from orion_neural.training.trainLoop import trainMiniLm
from orion_neural.transformer.miniTransformer import MiniTransformerLM
from orion_neural.validation import (
    defaultModelConfigPath,
    findRepoRoot,
    loadAllApprovedDatasetRecords,
    loadApprovedAllPlusPendingRecords,
    loadApprovedDataset,
    loadModelConfig,
    loadPendingDatasetRecords,
    movePendingJsonlToApproved,
    resolvePath,
    trainValSplit,
)
from orion_neural.validation.conversationDatabase import mergeRecordsIntoConversationDatabase
from orion_neural.validation.modelConfig import modelConfigV1ToJsonDict


def resolveTrainStreamLogPath(raw: str, run_dir: Path) -> Path | None:
    s = str(raw).strip()
    if not s:
        return None
    if s.lower() == "auto":
        return (run_dir / "trainingStream.jsonl").resolve()
    p = Path(s)
    return (run_dir / p).resolve() if not p.is_absolute() else p.resolve()


def parseBatchPreviewSteps(raw: str) -> set[int] | None:
    if not raw or not str(raw).strip():
        return None
    out: set[int] = set()
    for part in str(raw).split(","):
        p = part.strip()
        if not p:
            continue
        try:
            out.add(int(p))
        except ValueError:
            continue
    return out if out else None


def _warmStartDisabledByEnv() -> bool:
    return os.environ.get("ORION_TRAIN_NO_WARM_START", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _trainVerboseEnabled(args: argparse.Namespace) -> bool:
    if getattr(args, "verbose", False):
        return True
    return os.environ.get("ORION_TRAIN_VERBOSE", "").strip().lower() in ("1", "true", "yes")


def createRunDirectory(repo_root: Path, config) -> Path:
    base = resolvePath(repo_root, config.paths.models_training)
    stamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    run_dir = (base / f"run_{stamp}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="toyDataset.jsonl")
    parser.add_argument(
        "--from-pending",
        action="store_true",
        help="Train on all .jsonl files in storage/datasets/pending/ root only (merged order by filename).",
    )
    parser.add_argument(
        "--from-approved-all",
        action="store_true",
        help="Train on every .jsonl under storage/datasets/approved/ (merged, sorted by filename).",
    )
    parser.add_argument(
        "--from-approved-all-plus-pending",
        action="store_true",
        help="Train on all approved .jsonl plus all pending .jsonl (approved first, then pending by filename).",
    )
    parser.add_argument(
        "--promote-pending",
        action="store_true",
        help="After success: with --from-pending or --from-approved-all-plus-pending, move each pending .jsonl to approved/.",
    )
    parser.add_argument(
        "--promote-pending-replace",
        action="store_true",
        help="With --promote-pending: overwrite approved files with the same basename instead of a timestamped name.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--log-batch-preview-at",
        default="",
        help="Comma-separated global step numbers (e.g. 5,10,100) to print the first training sequence in that batch (decoded text).",
    )
    parser.add_argument(
        "--train-stream-log",
        default="",
        help="Append JSONL while training: message (+ token ids). Use 'auto' for run_dir/trainingStream.jsonl, or a path (relative paths are under run_dir).",
    )
    parser.add_argument(
        "--train-stream-log-every",
        type=int,
        default=1,
        help="Write one JSONL row every N global steps (first sequence in batch).",
    )
    parser.add_argument(
        "--extend-vocab",
        action="store_true",
        help="Load existing vocabulary.json if present and append new tokens from train+validation records; otherwise rebuild vocabulary from those records.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Log paths, dataset samples, vocab (or set ORION_TRAIN_VERBOSE=1).",
    )
    args = parser.parse_args()
    train_verbose = _trainVerboseEnabled(args)

    if args.promote_pending_replace and not args.promote_pending:
        raise SystemExit("--promote-pending-replace requires --promote-pending")
    if args.promote_pending and not (
        args.from_pending or args.from_approved_all_plus_pending
    ):
        raise SystemExit(
            "--promote-pending requires --from-pending or --from-approved-all-plus-pending"
        )
    if args.from_approved_all and args.from_pending:
        raise SystemExit("--from-approved-all cannot be combined with --from-pending")
    if args.from_approved_all_plus_pending and args.from_pending:
        raise SystemExit(
            "--from-approved-all-plus-pending cannot be combined with --from-pending"
        )
    if args.from_approved_all_plus_pending and args.from_approved_all:
        raise SystemExit(
            "--from-approved-all-plus-pending cannot be combined with --from-approved-all"
        )

    repo_root = findRepoRoot()
    if train_verbose:
        print(
            f"train_verbose repo_root={repo_root.resolve()} "
            f"mode=from_pending={args.from_pending} from_approved_all={args.from_approved_all} "
            f"from_approved_all_plus_pending={args.from_approved_all_plus_pending} "
            f"dataset={args.dataset!r} extend_vocab={args.extend_vocab}"
        )
    config = loadModelConfig(defaultModelConfigPath(repo_root))
    if args.epochs is not None:
        config = replace(
            config,
            training_hyperparams=replace(
                config.training_hyperparams,
                epochs=args.epochs,
            ),
        )
    if args.from_approved_all_plus_pending:
        records = loadApprovedAllPlusPendingRecords(repo_root, config)
    elif args.from_approved_all:
        records = loadAllApprovedDatasetRecords(repo_root, config)
    elif args.from_pending:
        if train_verbose:
            pd = resolvePath(repo_root, config.paths.datasets_pending).resolve()
            print(f"train_verbose phase=pending_dir path={pd}")
            pj = sorted(pd.glob("*.jsonl"))
            print(f"train_verbose phase=pending_jsonl count={len(pj)}")
            for p in pj:
                print(f"train_verbose phase=pending_jsonl file={p} bytes={p.stat().st_size}")
        records = loadPendingDatasetRecords(repo_root, config)
        records, db_stats = mergeRecordsIntoConversationDatabase(repo_root, records)
        print(
            "conversation_database "
            f"path={db_stats['path']} "
            f"records_in={db_stats['recordsIn']} "
            f"records_after_dedupe={db_stats['recordsAfterDedupe']} "
            f"skipped_duplicate_in_batch={db_stats['skippedDuplicateInBatch']} "
            f"new_hashes={db_stats['newHashesStored']} "
            f"total_hashes_in_store={db_stats['totalHashesInStore']}"
        )
    else:
        records = loadApprovedDataset(repo_root, config, args.dataset)
    if train_verbose:
        print(f"train_verbose phase=records_loaded count={len(records)}")
        for si, rec in enumerate(records[:12]):
            ip = " ".join(rec.input.split())[:160]
            op = " ".join(rec.output.split())[:160]
            print(f"train_verbose sample[{si}] input={ip!r} output={op!r}")
    train_records, val_records = trainValSplit(
        records,
        config.training_split.train_ratio,
        config.training_split.seed,
    )
    if train_verbose:
        print(
            f"train_verbose phase=split train_records={len(train_records)} "
            f"val_records={len(val_records)} train_ratio={config.training_split.train_ratio} "
            f"seed={config.training_split.seed}"
        )
    vocab_records = list(train_records) + list(val_records)

    vocab_dir = resolvePath(repo_root, config.vocab_persistence.relative_to)
    vocab_path = (vocab_dir / config.vocab_persistence.file_name).resolve()
    if args.extend_vocab and vocab_path.is_file():
        base = MiniTokenizer.load(vocab_path, config)
        tokenizer = mergeMiniTokenizerWithTrainRecords(base, vocab_records)
    else:
        tokenizer = buildMiniTokenizerFromRecords(vocab_records, config)
    saveTokenizer(tokenizer, repo_root)
    config = tokenizer.config
    if train_verbose:
        _, idtok = tokenizer.vocab_tables()
        print(
            f"train_verbose phase=tokenizer vocab_rows={len(idtok)} "
            f"vocab_path={vocab_path}"
        )

    train_sequences = recordsToTrainingSequences(train_records, tokenizer)
    val_sequences = recordsToTrainingSequences(val_records, tokenizer)
    if train_verbose:
        t0l = len(train_sequences[0]) if train_sequences else 0
        print(
            f"train_verbose phase=sequences train_seq={len(train_sequences)} "
            f"val_seq={len(val_sequences)} first_train_seq_len={t0l}"
        )
        if train_sequences:
            head = train_sequences[0][: min(48, len(train_sequences[0]))]
            ht = tokenizer.decode(head, skip_special=True)
            print(f"train_verbose first_train_ids_head={list(head)}")
            print(f"train_verbose first_train_text_head={ht!r}")

    if not train_sequences:
        raise RuntimeError("No training sequences produced")

    run_dir = createRunDirectory(repo_root, config)
    snap_path = run_dir / "modelConfigV1.snapshot.json"
    snap_path.write_text(
        json.dumps(modelConfigV1ToJsonDict(config), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(vocab_path, run_dir / "vocabulary.json")
    if train_verbose:
        print(f"train_verbose phase=run_dir path={run_dir.resolve()}")

    device = torch.device(args.device)
    model = MiniTransformerLM(config).to(device)
    if args.from_pending and not _warmStartDisabledByEnv():
        ckpt_resume = resolveWarmStartCheckpointPath(repo_root)
        if ckpt_resume is not None:
            try:
                ws_msg = applyCheckpointWarmStart(model, ckpt_resume, device)
                print(f"warm_start path={ckpt_resume} {ws_msg}")
            except ValueError as exc:
                raise RuntimeError(
                    f"Warm start falhou ({ckpt_resume}): {exc}. "
                    "Use ORION_TRAIN_NO_WARM_START=1 para treinar do zero ou alinhe o modelo ao checkpoint."
                ) from exc
        else:
            print("warm_start skipped=no_checkpoint_found (treino do zero)")
    elif args.from_pending:
        print("warm_start skipped=ORION_TRAIN_NO_WARM_START")

    preview_steps = parseBatchPreviewSteps(args.log_batch_preview_at)
    preview_tokenizer = tokenizer if preview_steps else None

    stream_path = resolveTrainStreamLogPath(args.train_stream_log, run_dir)
    stream_tok = tokenizer if stream_path is not None else None
    stream_every = max(1, int(args.train_stream_log_every))

    t_train0 = time.perf_counter()
    trainMiniLm(
        model,
        train_sequences,
        val_sequences,
        config,
        device,
        run_dir,
        batch_preview_tokenizer=preview_tokenizer,
        batch_preview_steps=preview_steps,
        stream_log_path=stream_path,
        stream_log_every=stream_every,
        stream_log_tokenizer=stream_tok,
    )
    print(f"training_elapsed_seconds={time.perf_counter() - t_train0:.3f}")
    if stream_path is not None:
        print(f"train_stream_log={stream_path}")

    if args.promote_pending:
        moved = movePendingJsonlToApproved(
            repo_root,
            config,
            replace_existing=args.promote_pending_replace,
        )
        if moved:
            manifest = run_dir / "promoted_pending_manifest.txt"
            manifest.write_text(
                "\n".join(str(p) for p in moved) + "\n",
                encoding="utf-8",
            )
            limit_raw = os.environ.get("ORION_PROMOTE_LOG_PREVIEW", "5").strip()
            try:
                preview_limit = max(0, int(limit_raw))
            except ValueError:
                preview_limit = 5
            head = [str(p) for p in moved[:preview_limit]]
            more = len(moved) - len(head)
            tail_note = f" promoted_pending_more={more}" if more > 0 else ""
            print(
                f"promoted_pending_files={len(moved)} "
                f"manifest={manifest} "
                f"destinations_preview={head}{tail_note}"
            )
        else:
            print("promoted_pending_files=0")

    training_base = resolvePath(repo_root, config.paths.models_training)
    (training_base / ".last_run_dir.txt").write_text(f"{run_dir}\n", encoding="utf-8")

    print(f"run_dir={run_dir}")


if __name__ == "__main__":
    main()
