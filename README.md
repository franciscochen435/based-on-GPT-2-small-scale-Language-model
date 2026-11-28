---
title: GPT-2 Like Model
colorFrom: blue
colorTo: gray
sdk: docker
pinned: false
---

# Small-Scale GPT-2-Style Language Model

A decoder-only Transformer language model implemented from scratch in PyTorch and trained on WikiText-103 with a custom 32K BPE tokenizer. The project covers the full pipeline: tokenizer training, model architecture, training with resumable checkpoints, KV-cached inference with three decoding strategies, an interactive Gradio demo, Docker packaging, and CI on GitHub Actions.

## Highlights

- **From-scratch architecture.** Multi-head causal self-attention, pre-LayerNorm blocks, GELU feed-forward layers, learned positional embeddings, and tied input/output embeddings. No `nn.Transformer` or pretrained weights.
- **Custom tokenizer.** Byte-pair encoding with a 32,000-token vocabulary trained on WikiText-103 using Hugging Face `tokenizers`.
- **Training.** AdamW with decoupled weight decay, linear warmup followed by cosine decay, gradient clipping, best-on-validation checkpoint selection, and resumable training.
- **Efficient inference.** A preallocated, fixed-shape key/value cache cuts per-token decoding latency by up to **5.9×** on CPU and **2–4×** on an Apple GPU, and produces exactly the same output as full recomputation.
- **Decoding.** Greedy, top-k, and nucleus (top-p) sampling with temperature, a repetition penalty, and special-token suppression.
- **Engineering.** Gradio demo, Docker image, and a unit and integration test suite that runs on every push and pull request.

## Results

| Metric | Value |
|---|---|
| Test perplexity (WikiText-103) | **33.07** |
| Parameters | 33.7M |
| Training steps | 200K (~0.8B tokens) |
| KV-cache decoding speedup, 248 new tokens (CPU / Apple GPU) | **4.9–5.9× / 13.5–14.1×** |

## Model

| Hyperparameter | Value |
|---|---|
| Layers | 12 |
| Hidden size (`d_model`) | 384 |
| Attention heads | 6 (head dim 64) |
| Feed-forward size (`d_ff`) | 1536 |
| Context length | 256 tokens |
| Vocabulary | 32,000 (BPE) |
| Dropout | 0.1 |

Hyperparameters live in [`config.py`](config.py).

## Training

| Setting | Value |
|---|---|
| Dataset | WikiText-103 (raw), loaded with Hugging Face `datasets` |
| Optimizer | AdamW, lr 2e-4, weight decay 0.01 (none on biases or LayerNorm) |
| Schedule | 3,000 warmup steps, then cosine decay to 1% of peak |
| Batch size | 16 sequences × 256 tokens |
| Steps | 20 epochs × 10,000 steps |
| Gradient clipping | Global norm 1.0 |
| Checkpointing | Latest state in `checkpoints/latest.pt` (resumes automatically); best validation model in `best_gpt_model.pt` |

After training, the best validation checkpoint is evaluated on the test split. Test perplexity is `exp(mean cross-entropy loss)`.

## Inference with a KV Cache

Without a cache, every new token requires a forward pass over the entire sequence, so the keys and values of earlier tokens are recomputed at every step. With a cache, each attention layer stores its keys and values, and each step processes only the newest token.

Implementation notes:

- [`transformer/KVCache.py`](transformer/KVCache.py) preallocates one `(batch, heads, 256, head_dim)` buffer for keys and one for values per layer. Each step writes the new token's keys/values into the buffers in place, so nothing is reallocated as the sequence grows.
- Attention always runs over the **full** 256-position buffer, and the causal mask hides positions that have not been written yet. Every decoding step therefore has the same tensor shapes.
- The buffers are zero-initialised. Unwritten value rows get attention weight 0, and `0 × NaN = NaN` if they held uninitialised memory.
- The causal mask is precomputed as a boolean buffer, so attention does not evaluate `mask == 0` in every layer at every step. The original float `mask` buffer is still saved, so existing checkpoints load unchanged.
- Positional embeddings start at the cached length (`cache.pos`). Positions are absolute. When a generated sequence grows past the 256-token context window, the window slides and the cache is rebuilt (reusing the same buffers) from the cropped context.
- `TextGenerator(..., use_cache=True)` is the default. Pass `use_cache=False` to compare against full recomputation.

```python
cache = model.new_kv_cache(batch_size=1)
logits = model(prompt_ids, kv_cache=cache)        # prefill
logits = model(next_token_ids, kv_cache=cache)    # one step; cache.pos advances in place
cache.reset()                                     # reuse the buffers for a new sequence
```

The default call `model(input_ids)`, which training uses, is unchanged.

### Why a fixed-shape cache

The first version of the cache grew each layer's keys and values with `torch.cat` at every step. On CPU it worked as expected. On the Apple GPU it made short generations *slower* than no cache. To find out why, three cache implementations were compared with the same model and benchmark:

| Implementation | CPU, 32 / 248 new tokens | Apple GPU, 32 / 248 new tokens |
|---|---:|---:|
| Grow the cache with `torch.cat` (original) | 3.0–3.1× / 4.6–5.4× | **0.85–0.89×** / 5.4–5.5× |
| Preallocated buffer, attend over the written prefix | 2.8–3.0× / 4.9–5.9× | 1.2–1.3× / 7.9–8.8× |
| Preallocated buffer, attend over the full window + mask (**current**) | 2.3–2.8× / 4.9–5.9× | **1.9–2.1×** / 13.5–14.1× |

Speedups are relative to no cache, as ranges over two runs.

- Removing the per-step reallocation helped on the GPU, but most of the gain came only once the tensor shapes stopped changing between steps.
- The fixed-shape version deliberately computes attention scores for all 256 positions at every step. On the GPU it is still the fastest at every length.
- At this model size, per-operation dispatch overhead, not arithmetic, dominates GPU decoding.
- On CPU, where cost tracks arithmetic, the extra work makes very short generations slightly slower. From about 128 new tokens on, the three versions are on par.

### Benchmark

These numbers come from greedy decoding in float32 with batch size 1 and an 8-token prompt. Each result is the fastest of 3 runs after a full-length warm-up, and the table shows the range over two separate runs. The model uses the configuration above with random weights, because weights do not affect speed. Hardware: Apple M2 MacBook Air.

| New tokens | CPU, no cache | CPU, KV cache | CPU speedup | GPU (MPS), no cache | GPU, KV cache | GPU speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 14.1–14.4 ms | 5.2–6.2 ms | 2.3–2.8× | 17.6–18.5 ms | 8.8–9.5 ms | 1.9–2.1× |
| 64 | 16.1–16.6 | 4.7–6.0 | 2.7–3.5× | 20.5–21.7 | 8.7–9.6 | 2.1–2.5× |
| 128 | 21.3–23.0 | 4.7–5.1 | 4.5× | 28.1–32.5 | 8.4–10.3 | 2.7–3.9× |
| 248 | 28.3–28.6 | 4.8–5.8 | 4.9–5.9× | 120.6–124.4 | 8.5–9.2 | 13.5–14.1× |

Times are per generated token.

Observations:

- Without a cache, the cost per token grows with sequence length. With the cache, it stays roughly flat on both devices.
- On the GPU, uncached decoding slows down sharply between 128 and 248 tokens, which inflates the speedup at 248 tokens. The 32–128 token range is more representative.
- For this small model, the CPU decodes about as fast as the GPU. The Hugging Face Space runs on CPU.
- The cache always holds the full context: `2 × layers × 256 × d_model × 4 bytes`, which is 9 MB for this model.
- The cached and uncached outputs are identical. The test suite verifies this (`KVCacheTests`).
- MPS timings vary noticeably between runs. Compare settings within the same run.

To reproduce:

```bash
python benchmark_kv_cache.py --device cpu
python benchmark_kv_cache.py --device mps            # or cuda
python benchmark_kv_cache.py --device mps --steps    # also per-step latency vs. position
python benchmark_kv_cache.py --device mps --profile  # torch.profiler op breakdown
python benchmark_kv_cache.py --checkpoint gpt_model.pt
```

## Getting Started

### Install

```bash
git clone https://github.com/franciscochen435/based-on-GPT-2-small-scale-Language-model.git
cd based-on-GPT-2-small-scale-Language-model
pip install torch tokenizers datasets matplotlib gradio pytest
```

### Train

```bash
python TransformerTrainer.py
```

WikiText-103 downloads automatically. Training resumes from `checkpoints/latest.pt` if that file exists. When training finishes, the script writes `best_gpt_model.pt`, `gpt_model.pt`, and `learning_curve.png`. A GPU is strongly recommended, and Google Colab works.

### Generate Text

```bash
python generate_samples.py
```

This script loads `gpt_model.pt`, runs greedy, top-k, and nucleus decoding on a set of prompts, and writes `generated_samples.json` and `generated_samples.txt`.

### Run the Demo

```bash
python app.py                      # http://localhost:7860
```

Or run it with Docker:

```bash
docker build -t gpt2-small .
docker run -p 7860:7860 gpt2-small
```

The demo lists every `*.pt` checkpoint in the project root and in `models/`.

### Test

```bash
pytest -q test_project.py
```

## Project Structure

```
├── transformer/
│   ├── Embedding.py            # token + learned positional embeddings
│   ├── SelfAttention.py        # multi-head causal self-attention (with KV cache)
│   ├── KVCache.py              # preallocated fixed-shape key/value cache
│   ├── FeedForward.py          # position-wise MLP (GELU)
│   ├── TransformerBlock.py     # pre-LN residual block
│   ├── TransformerModel.py     # full decoder-only model
│   └── TransformerBuilder.py   # Builder for model construction
├── tokenizer/                  # BPE tokenizer training scripts and trained tokenizer
├── BaseTokenizer.py            # tokenizer interface
├── HFTokenizerAdapter.py       # Adapter over Hugging Face tokenizers
├── TokenizerFactory.py         # Factory for tokenizer backends
├── BaseTrainer.py              # trainer interface (template method: run())
├── TransformerTrainer.py       # data loading, optimization, evaluation
├── TrainingObserver.py         # Observer-based training progress reporting
├── checkpoint.py               # save/load resumable checkpoints
├── dataset.py                  # sliding-window language-modeling dataset
├── generate_samples.py         # TextGenerator: greedy / top-k / nucleus decoding
├── benchmark_kv_cache.py       # KV cache latency benchmark
├── app.py                      # Gradio demo
├── test_project.py             # unit and integration tests
├── config.py                   # hyperparameters
├── Dockerfile
└── .github/workflows/ci-cd.yml
```

The codebase uses standard design patterns to keep components decoupled. A **Builder** constructs the model. A **Factory** and an **Adapter** let tokenizer backends be swapped. **Observers** report training progress, so logging is separate from the training loop. `BaseTrainer` defines the training workflow, and concrete trainers fill in each step.

## Continuous Integration

GitHub Actions runs on every push and pull request to `main`. It installs dependencies, byte-compiles all sources, and runs the full test suite. The suite covers each module's shape contracts and input validation, weight tying, the model builder, the learning-rate schedule, checkpoint round-trips, end-to-end training steps, and KV-cache equivalence.
