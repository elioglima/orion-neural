from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

from orion_neural.inference.textGenerator import generateGreedy
from orion_neural.tokenizer.miniTokenizer import MiniTokenizer, splitTextToTokens
from orion_neural.transformer.miniTransformer import MiniTransformerLM
from orion_neural.validation import defaultModelConfigPath, findRepoRoot, loadModelConfig
from orion_neural.validation.storagePaths import resolvePath


def _envTruthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _promptLearnLogEnabled() -> bool:
    v = os.environ.get("ORION_PROMPT_LOG", "").strip().lower()
    if v in ("0", "false", "no", "off"):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Diagnostics on stderr (or ORION_INFER_VERBOSE=1).",
    )
    args = parser.parse_args()
    verbose = args.verbose or _envTruthy("ORION_INFER_VERBOSE")
    err = sys.stderr

    repo_root = findRepoRoot()
    ckpt_path = Path(args.checkpoint).resolve()
    run_dir = ckpt_path.parent
    local_vocab = run_dir / "vocabulary.json"
    snap_cfg = run_dir / "modelConfigV1.snapshot.json"
    if local_vocab.is_file():
        cfg_path = snap_cfg if snap_cfg.is_file() else defaultModelConfigPath(repo_root)
        base_config = loadModelConfig(cfg_path)
        tokenizer = MiniTokenizer.load(local_vocab, base_config)
        vocab_source = str(local_vocab)
    else:
        cfg_path = defaultModelConfigPath(repo_root)
        base_config = loadModelConfig(cfg_path)
        vocab_dir = resolvePath(repo_root, base_config.vocab_persistence.relative_to)
        vocab_path = vocab_dir / base_config.vocab_persistence.file_name
        tokenizer = MiniTokenizer.load(vocab_path, base_config)
        vocab_source = str(vocab_path)
    config = tokenizer.config

    model = MiniTransformerLM(config)
    payload = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    state = payload["model_state"]
    emb = state.get("embedding.weight")
    emb_shape = tuple(emb.shape) if hasattr(emb, "shape") else None
    _, id_to_token = tokenizer.vocab_tables()
    vocab_rows = len(id_to_token)
    raw_toks = splitTextToTokens(args.prompt)
    enc_ids = tokenizer.encode(args.prompt)
    unk_id = config.special_tokens.unk_id
    unk_n = sum(1 for x in enc_ids if x == unk_id)
    max_new = config.training_hyperparams.inference_max_new_tokens
    vocab_note = (
        "ficheiro vocabulary.json ao lado do checkpoint (alinhado ao treino desse run)"
        if (run_dir / "vocabulary.json").is_file()
        else "vocab global em storage/vocab (pode divergir do checkpoint se não activaste a versão certa)"
    )
    if _promptLearnLogEnabled() and not verbose:
        print(
            "[prompt] Como funciona: o texto é cortado em tokens (palavras/símbolos); "
            "o modelo prevê o token seguinte várias vezes até parar ou atingir o limite.\n"
            f"[prompt] Checkpoint: {ckpt_path}\n"
            f"[prompt] Vocabulário: {vocab_rows} entradas; pesos embedding: {emb_shape}; "
            f"origem: {vocab_note}\n"
            f"[prompt] A tua frase virou {len(raw_toks)} tokens; ids: {enc_ids}; "
            f"__unk__ no prompt: {unk_n} (se > 0, há palavras fora do vocabulário).\n"
            f"[prompt] Geração: até {max_new} tokens novos (inferenceMaxNewTokens no config).\n"
            "[prompt] Modo aula: ORION_INFER_VERBOSE=1 mostra cada passo (argmax e top-5 logits). "
            "Silenciar este resumo: ORION_PROMPT_LOG=0.",
            file=err,
            flush=True,
        )
    if verbose:
        print(
            f"infer_verbose repo_root={repo_root}\n"
            f"infer_verbose checkpoint={ckpt_path}\n"
            f"infer_verbose vocab_source={vocab_source}\n"
            f"infer_verbose config_file={cfg_path}\n"
            f"infer_verbose vocab_rows={vocab_rows} model_vocab_size={config.vocab_size}\n"
            f"infer_verbose checkpoint_embedding_shape={emb_shape}\n"
            f"infer_verbose prompt={args.prompt!r}\n"
            f"infer_verbose prompt_split_tokens={raw_toks}\n"
            f"infer_verbose prompt_token_ids={enc_ids} unk_count_in_prompt={unk_n}",
            file=err,
            flush=True,
        )

    model.load_state_dict(state)
    device = torch.device(args.device)
    model.to(device)

    text = generateGreedy(
        model,
        tokenizer,
        args.prompt,
        device,
        config,
        verbose=verbose,
        verbose_stream=err,
    )
    if verbose:
        print(f"infer_verbose output={text!r}", file=err, flush=True)
    elif _promptLearnLogEnabled() and not verbose:
        print(
            f"[prompt] Resposta (stdout abaixo): {len(text)} caracteres; "
            f"pré-visualização: {text[:200]!r}{'...' if len(text) > 200 else ''}",
            file=err,
            flush=True,
        )
    print(text)


if __name__ == "__main__":
    main()
