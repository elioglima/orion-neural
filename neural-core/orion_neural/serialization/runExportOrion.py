from __future__ import annotations

import argparse
import uuid
from pathlib import Path

from orion_neural.serialization.orionArchive import writeOrionModelFile
from orion_neural.validation import defaultModelConfigPath, findRepoRoot, loadModelConfig
from orion_neural.validation.storagePaths import resolvePath


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--vocab", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--model-id", default="")
    args = parser.parse_args()

    repo_root = findRepoRoot()
    ckpt = args.checkpoint.resolve()
    if args.config is None:
        snap = ckpt.parent / "modelConfigV1.snapshot.json"
        config_path = snap if snap.is_file() else defaultModelConfigPath(repo_root)
    else:
        config_path = args.config.resolve()

    cfg_obj = loadModelConfig(config_path)

    if args.vocab is None:
        local_v = ckpt.parent / "vocabulary.json"
        if local_v.is_file():
            vocab_path = local_v.resolve()
        else:
            rel = cfg_obj.vocab_persistence.relative_to.strip("/\\")
            name = cfg_obj.vocab_persistence.file_name
            vocab_path = (repo_root / rel / name).resolve()
    else:
        vocab_path = args.vocab.resolve()

    if args.output is None:
        active_dir = resolvePath(repo_root, cfg_obj.paths.models_active)
        out = active_dir / "model.orion"
    else:
        out = args.output.resolve()

    mid = args.model_id.strip() or uuid.uuid4().hex
    header = writeOrionModelFile(
        output_path=out,
        checkpoint_path=ckpt,
        config_path=config_path,
        vocab_path=vocab_path,
        model_id=mid,
    )
    print(f"wrote={out} model_id={header.model_id} format_version={header.format_version}")


if __name__ == "__main__":
    main()
