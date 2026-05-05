from __future__ import annotations

import argparse
import shutil
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch

from orion_neural.tokenizer.vocabularyBuilder import buildMiniTokenizerFromRecords, saveTokenizer
from orion_neural.training.sequenceCollator import recordsToTrainingSequences
from orion_neural.training.trainLoop import trainMiniLm
from orion_neural.transformer.miniTransformer import MiniTransformerLM
from orion_neural.validation import (
    batchRecords,
    defaultModelConfigPath,
    findRepoRoot,
    loadApprovedDataset,
    loadModelConfig,
    trainValSplit,
)
from orion_neural.validation.storagePaths import resolvePath


def createRunDirectory(repo_root: Path, config) -> Path:
    base = resolvePath(repo_root, config.paths.models_training)
    stamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
    run_dir = (base / f"run_{stamp}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="toyDataset.jsonl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    repo_root = findRepoRoot()
    config = loadModelConfig(defaultModelConfigPath(repo_root))
    if args.epochs is not None:
        config = replace(
            config,
            training_hyperparams=replace(
                config.training_hyperparams,
                epochs=args.epochs,
            ),
        )
    records = loadApprovedDataset(repo_root, config, args.dataset)
    train_records, val_records = trainValSplit(
        records,
        config.training_split.train_ratio,
        config.training_split.seed,
    )

    tokenizer = buildMiniTokenizerFromRecords(train_records, config)
    saveTokenizer(tokenizer, repo_root)

    train_sequences = recordsToTrainingSequences(train_records, tokenizer)
    val_sequences = recordsToTrainingSequences(val_records, tokenizer)

    if not train_sequences:
        raise RuntimeError("No training sequences produced")

    run_dir = createRunDirectory(repo_root, config)
    shutil.copy2(defaultModelConfigPath(repo_root), run_dir / "modelConfigV1.snapshot.json")

    device = torch.device(args.device)
    model = MiniTransformerLM(config).to(device)

    trainMiniLm(
        model,
        train_sequences,
        val_sequences,
        config,
        device,
        run_dir,
    )

    print(f"run_dir={run_dir}")


if __name__ == "__main__":
    main()
