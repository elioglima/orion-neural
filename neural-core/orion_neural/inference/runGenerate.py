from __future__ import annotations

import argparse

import torch

from orion_neural.inference.textGenerator import generateGreedy
from orion_neural.tokenizer.miniTokenizer import MiniTokenizer
from orion_neural.transformer.miniTransformer import MiniTransformerLM
from orion_neural.validation import defaultModelConfigPath, findRepoRoot, loadModelConfig
from orion_neural.validation.storagePaths import resolvePath


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    repo_root = findRepoRoot()
    config = loadModelConfig(defaultModelConfigPath(repo_root))
    vocab_dir = resolvePath(repo_root, config.vocab_persistence.relative_to)
    vocab_path = vocab_dir / config.vocab_persistence.file_name
    tokenizer = MiniTokenizer.load(vocab_path, config)

    model = MiniTransformerLM(config)
    payload = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(payload["model_state"])
    device = torch.device(args.device)
    model.to(device)

    text = generateGreedy(model, tokenizer, args.prompt, device, config)
    print(text)


if __name__ == "__main__":
    main()
