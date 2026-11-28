import torch
import torch.nn as nn
from .Embedding import Embedding
from .KVCache import KVCache
from .TransformerBlock import TransformerBlock

# GPT-style Transformer (decoder-only architecture)
# Perform next-token prediction (language modeling)
#     - Output probability distribution over vocabulary for each position
class TransformerModel(nn.Module):
    def __init__(self, vocab_size, max_seq_len, d_model, n_heads, n_layers, d_ff, dropout):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.embed = Embedding(vocab_size, d_model, max_seq_len, dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, max_seq_len, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.embed.token_embed.weight

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def new_kv_cache(self, batch_size, device=None, dtype=None):
        """Allocate a KVCache matching this model, on its device and dtype by default."""
        p = self.lm_head.weight
        return KVCache(len(self.blocks), batch_size, self.n_heads, self.max_seq_len, self.head_dim,
                       device=device or p.device, dtype=dtype or p.dtype)

    def forward(self, input_ids, kv_cache=None):
        # kv_cache: optional KVCache from new_kv_cache(). input_ids then holds only tokens not
        # yet in the cache; their keys/values are written into it in place and cache.pos
        # advances by T. Training and other callers omit it and get plain logits.
        if input_ids.dim() != 2:
            raise ValueError(
                f"input_ids must have shape(B, T), got shape {tuple(input_ids.shape)}."
            )
        start_pos = kv_cache.pos if kv_cache is not None else 0
        x = self.embed(input_ids, start_pos=start_pos)
        for i, block in enumerate(self.blocks):
            x = block(x, kv_cache=kv_cache[i] if kv_cache is not None else None)
        x = self.ln_f(x)
        logits = self.lm_head(x)   # (B, T, vocab_size)
        if kv_cache is not None:
            kv_cache.advance(input_ids.size(1))
        return logits
