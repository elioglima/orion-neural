from __future__ import annotations

import sys
from typing import Optional

import torch

from orion_neural.tokenizer.miniTokenizer import MiniTokenizer
from orion_neural.transformer.miniTransformer import MiniTransformerLM
from orion_neural.validation.modelConfig import ModelConfigV1


def _tokenLabel(tokenizer: MiniTokenizer, idx: int) -> str:
    _, id_to_token = tokenizer.vocab_tables()
    if 0 <= idx < len(id_to_token):
        return id_to_token[idx]
    return "?"


def generateGreedy(
    model: MiniTransformerLM,
    tokenizer: MiniTokenizer,
    prompt: str,
    device: torch.device,
    config: ModelConfigV1,
    *,
    verbose: bool = False,
    verbose_stream: Optional[object] = None,
) -> str:
    out = verbose_stream if verbose_stream is not None else sys.stderr
    st = config.special_tokens
    max_new = config.training_hyperparams.inference_max_new_tokens
    max_pos = config.max_positions
    prefix = [st.bos_id] + tokenizer.encode(prompt) + [st.eos_id]
    ids = list(prefix)
    prefix_len = len(prefix)
    model.eval()
    if verbose:
        print(
            f"infer_verbose generate max_new_tokens={max_new} max_positions={max_pos} "
            f"prefix_len={prefix_len} (bos + prompt_ids + eos)",
            file=out,
            flush=True,
        )
    with torch.no_grad():
        for step_i in range(max_new):
            window = ids if len(ids) <= max_pos else ids[-max_pos:]
            batch = torch.tensor([window], dtype=torch.long, device=device)
            logits = model(batch)
            next_logits = logits[0, -1, :]
            next_id = int(torch.argmax(next_logits))
            if verbose:
                k = min(5, int(next_logits.shape[0]))
                topv, topi = torch.topk(next_logits, k=k)
                top_parts = [
                    f"{int(topi[j])}:{_tokenLabel(tokenizer, int(topi[j]))}({float(topv[j]):.2f})"
                    for j in range(k)
                ]
                print(
                    f"infer_verbose step={step_i} argmax_id={next_id} "
                    f"argmax_tok={_tokenLabel(tokenizer, next_id)!r} top{k}=[{', '.join(top_parts)}]",
                    file=out,
                    flush=True,
                )
            ids.append(next_id)
            if next_id == st.eos_id:
                break
    return tokenizer.decode(ids[prefix_len:], skip_special=True).strip()
