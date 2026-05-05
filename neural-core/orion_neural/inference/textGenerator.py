from __future__ import annotations

import torch

from orion_neural.tokenizer.miniTokenizer import MiniTokenizer
from orion_neural.transformer.miniTransformer import MiniTransformerLM
from orion_neural.validation.modelConfig import ModelConfigV1


def generateGreedy(
    model: MiniTransformerLM,
    tokenizer: MiniTokenizer,
    prompt: str,
    device: torch.device,
    config: ModelConfigV1,
) -> str:
    st = config.special_tokens
    max_new = config.training_hyperparams.inference_max_new_tokens
    max_pos = config.max_positions
    ids = [st.bos_id] + tokenizer.encode(prompt) + [st.eos_id]
    model.eval()
    with torch.no_grad():
        for _ in range(max_new):
            window = ids if len(ids) <= max_pos else ids[-max_pos:]
            batch = torch.tensor([window], dtype=torch.long, device=device)
            logits = model(batch)
            next_logits = logits[0, -1, :]
            next_id = int(torch.argmax(next_logits))
            ids.append(next_id)
            if next_id == st.eos_id:
                break
    return tokenizer.decode(ids, skip_special=True)
