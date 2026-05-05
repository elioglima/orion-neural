from __future__ import annotations

import argparse
from pathlib import Path

import torch

from orion_neural.inference.textGenerator import generateGreedy
from orion_neural.serialization.orionArchive import loadBundleFromOrion
from orion_neural.serialization.orionWeightVerify import verifyOrionAgainstCheckpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orion", required=True, type=Path)
    parser.add_argument("--verify-checkpoint", type=Path, default=None)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    path = args.orion.resolve()

    if args.verify_checkpoint is not None:
        verifyOrionAgainstCheckpoint(path, args.verify_checkpoint.resolve())
        print("verify_ok")
        return

    model, tokenizer, config, header = loadBundleFromOrion(path)
    print(
        f"loaded model_id={header.model_id} format_version={header.format_version}",
    )
    if args.prompt:
        device = torch.device(args.device)
        model.to(device)
        text = generateGreedy(model, tokenizer, args.prompt, device, config)
        print(text)


if __name__ == "__main__":
    main()
