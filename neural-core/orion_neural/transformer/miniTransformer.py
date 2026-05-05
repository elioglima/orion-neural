from __future__ import annotations

import torch
import torch.nn as nn

from orion_neural.validation.modelConfig import ModelConfigV1


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dim_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model,
            num_heads,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.ReLU(),
            nn.Linear(dim_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        attn_mask = torch.nn.Transformer.generate_square_subsequent_mask(
            seq_len,
            device=x.device,
            dtype=x.dtype,
        )
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        h = self.ln2(x)
        x = x + self.ff(h)
        return x


class MiniTransformerLM(nn.Module):
    def __init__(self, config: ModelConfigV1) -> None:
        super().__init__()
        st = config.special_tokens
        if config.embedding_dim != config.attention_dim:
            raise ValueError("V1 expects embedding_dim == attention_dim for single-head block")
        self._config = config
        self.embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim,
            padding_idx=st.pad_id,
        )
        self.pos_embedding = nn.Embedding(config.max_positions, config.embedding_dim)
        self.block = TransformerBlock(
            config.embedding_dim,
            1,
            config.ffn_hidden_dim,
        )
        self.ln_f = nn.LayerNorm(config.embedding_dim)
        self.lm_head = nn.Linear(
            config.embedding_dim,
            config.projection_vocab_dim,
            bias=False,
        )

    @property
    def config(self) -> ModelConfigV1:
        return self._config

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        b, seq = token_ids.shape
        positions = torch.arange(seq, device=token_ids.device).unsqueeze(0).expand(b, seq)
        x = self.embedding(token_ids) + self.pos_embedding(positions)
        x = self.block(x)
        x = self.ln_f(x)
        return self.lm_head(x)
