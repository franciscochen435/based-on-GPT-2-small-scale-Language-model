import torch


class KVCache:
    """Preallocated key/value cache for incremental decoding.

    Holds one (B, H, max_seq_len, D) buffer for K and one for V per layer. Each step
    writes the new keys/values into the buffers with a slice assignment, so nothing is
    reallocated as the sequence grows. Attention always reads the full buffer and the
    causal mask hides positions that have not been written yet, so every decode step
    runs with the same tensor shapes.

    Constant shapes are what make this fast on the Apple GPU (MPS): with this model's
    configuration, attending over only the written prefix (a growing shape) was 1.5-2x
    slower per token, and the original cache, grown with torch.cat, was slower than no
    cache at all for short outputs. The cost is that each step computes max_seq_len
    attention scores instead of pos + 1; on CPU that makes very short generations slightly
    slower, and longer ones are on par (see README, "Benchmark").

    The buffers are zero-initialised on purpose: unwritten V rows get attention weight 0,
    and 0 * NaN would be NaN if they held uninitialised memory.

    Usage: cache = model.new_kv_cache(batch_size); model(ids, kv_cache=cache) prefills,
    then model(next_ids, kv_cache=cache) per step. The model advances `pos` after all
    layers have written. Call reset() to reuse the buffers for a new sequence.
    """

    def __init__(self, n_layers, batch_size, n_heads, max_seq_len, head_dim,
                 device=None, dtype=torch.float32):
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.pos = 0
        shape = (batch_size, n_heads, max_seq_len, head_dim)
        self.layers = [
            LayerKVCache(self,
                         torch.zeros(shape, device=device, dtype=dtype),
                         torch.zeros(shape, device=device, dtype=dtype))
            for _ in range(n_layers)
        ]

    def __len__(self):
        return len(self.layers)

    def __getitem__(self, i):
        return self.layers[i]

    def reset(self):
        # Stale values past pos are always masked out, so there is no need to zero them.
        self.pos = 0

    def advance(self, n):
        self.pos += n

    def nbytes(self):
        return sum(l.k.numel() * l.k.element_size() * 2 for l in self.layers)


class LayerKVCache:
    """One layer's view of a KVCache. Owned by the parent, which tracks `pos`."""

    def __init__(self, parent, k, v):
        self.parent = parent
        self.k = k
        self.v = v

    @property
    def pos(self):
        return self.parent.pos

    def update(self, k_new, v_new):
        """Write (B, H, T, D) keys/values at the current position and return the full
        (B, H, max_seq_len, D) K and V buffers for attention."""
        B, _, T, _ = k_new.shape
        if B != self.k.size(0):
            raise ValueError(f"Batch size {B} does not match cache batch size {self.k.size(0)}.")
        start = self.pos
        end = start + T
        if end > self.k.size(2):
            raise ValueError(f"Input sequence length {end} exceeds max_seq_len {self.k.size(2)}.")
        self.k[:, :, start:end] = k_new
        self.v[:, :, start:end] = v_new
        return self.k, self.v
