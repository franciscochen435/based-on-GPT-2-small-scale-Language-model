import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import *

# For each token, calculate the dependency with other tokens.
class SelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, max_seq_len, dropout=0.15):
        super().__init__()
        # it is multi-heap self-attention, making sure each head has the same dimension
        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.max_seq_len = max_seq_len

        # q: query, k: key, v: value
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        tril = torch.tril(torch.ones(max_seq_len, max_seq_len)).unsqueeze(0).unsqueeze(0)
        # Kept (float, persistent) so existing checkpoints, which contain it, still load.
        self.register_buffer("mask", tril)
        # True where attention is NOT allowed. Precomputed so forward() does not have to
        # evaluate `mask == 0` in every layer at every step. Not saved in checkpoints.
        self.register_buffer("blocked", tril == 0, persistent=False)

    def forward(self, x, kv_cache=None):
        # kv_cache: optional LayerKVCache (see KVCache.py). With a cache, x holds only the
        # new tokens; their K/V are written into the preallocated buffer and attention runs
        # over the whole buffer, with the causal mask hiding positions not yet written.
        B, T, C = x.shape
        past_len = kv_cache.pos if kv_cache is not None else 0
        if past_len + T > self.max_seq_len:
            raise ValueError(
                f"Input sequence length {past_len + T} exceeds max_seq_len {self.max_seq_len}."
            )

        Q = self.q_proj(x)  # (B, T, C)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # (B, H, T, D)
        # Batch, #head, #token, #dim in each head
        Q = Q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            K, V = kv_cache.update(K, V)  # (B, H, max_seq_len, D)

        L = K.size(2)  # T without a cache, max_seq_len with one
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, T, L)

        # Casual mask, making sure the model can only view the previous value.
        # Rows are the new tokens' absolute positions; columns are key positions 0..L-1.
        # Row i of the lower-triangular mask blocks every column > i, which also hides
        # cache positions that have not been written yet.
        scores = scores.masked_fill(self.blocked[:, :, past_len:past_len + T, :L], float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = attn @ V  # (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)
