"""Benchmark greedy generation with and without the KV cache.

Measures the model alone (no tokenizer), using the architecture in config.py.
Weights do not affect speed, so a checkpoint is optional.

Examples:
    python benchmark_kv_cache.py                      # auto device, random weights
    python benchmark_kv_cache.py --device cpu
    python benchmark_kv_cache.py --device cuda --checkpoint gpt_model.pt
    python benchmark_kv_cache.py --device mps --dtype float16
    python benchmark_kv_cache.py --device mps --steps        # per-step latency vs position
    python benchmark_kv_cache.py --device mps --profile      # torch.profiler op breakdown
"""
import argparse
import csv
import platform
import statistics
import time

import torch

from config import vocab_size, max_seq_len, d_model, n_heads, n_layers, d_ff
from transformer.TransformerBuilder import TransformerModelBuilder


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def build_model(device, dtype, checkpoint):
    model = (
        TransformerModelBuilder()
        .with_vocab_size(vocab_size).with_max_seq_len(max_seq_len)
        .with_d_model(d_model).with_n_heads(n_heads).with_n_layers(n_layers)
        .with_d_ff(d_ff).with_dropout(0.0)
        .build()
    )
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False))
    return model.to(device=device, dtype=dtype).eval()


@torch.no_grad()
def generate(model, prompt, new_tokens, use_cache, step_times=None, device=None):
    """Greedy decode. If step_times is a list, append the synced latency (ms) of each step."""
    ids = prompt
    cache = model.new_kv_cache(prompt.size(0)) if use_cache else None
    for i in range(new_tokens):
        if step_times is not None:
            sync(device)
            t0 = time.perf_counter()
        if use_cache:
            logits = model(ids if i == 0 else ids[:, -1:], kv_cache=cache)
        else:
            logits = model(ids)
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_tok], dim=1)
        if step_times is not None:
            sync(device)
            step_times.append(1000 * (time.perf_counter() - t0))
    return ids


def time_run(model, prompt, new_tokens, use_cache, device, repeats):
    generate(model, prompt, new_tokens, use_cache)  # warm-up over every shape this run will use
    best = float("inf")
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        generate(model, prompt, new_tokens, use_cache)
        sync(device)
        best = min(best, time.perf_counter() - t0)
    return best


def per_step(model, prompt, new_tokens, use_cache, device, repeats):
    """Per-step median latency (ms) over `repeats` runs, after one warm-up run."""
    generate(model, prompt, new_tokens, use_cache)
    runs = []
    for _ in range(max(repeats, 1)):
        t = []
        generate(model, prompt, new_tokens, use_cache, t, device)
        runs.append(t)
    return [statistics.median(col) for col in zip(*runs)]


def slope_ms_per_100(times, prompt_len):
    """Least-squares slope of decode-step latency vs position, in ms per 100 positions."""
    ys = times[1:]  # skip step 0 (prefill)
    xs = list(range(prompt_len + 1, prompt_len + 1 + len(ys)))
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return 100 * num / den


def profile(model, prompt, new_tokens, device):
    from torch.profiler import profile as tprofile, ProfilerActivity
    generate(model, prompt, new_tokens, True)  # warm-up
    if device == "mps":
        # Emits os_signpost intervals; open Instruments (Logging / Metal System Trace) to see them.
        torch.mps.profiler.start(mode="interval", wait_until_completed=True)
    with tprofile(activities=[ProfilerActivity.CPU]) as prof:
        generate(model, prompt, new_tokens, True)
        sync(device)
    if device == "mps":
        torch.mps.profiler.stop()
    print(f"\ntorch.profiler, cached generation of {new_tokens} tokens "
          f"(CPU-side op time; on MPS GPU time shows up mostly as sync/wait):")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--prompt-len", type=int, default=8)
    ap.add_argument("--new-tokens", default="32,64,128,248",
                    help="comma-separated; prompt-len + new tokens must be <= max_seq_len")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--steps", action="store_true", help="also record per-step latency")
    ap.add_argument("--profile", action="store_true", help="profile one cached run")
    ap.add_argument("--out", default=None, help="CSV path (default: kv_bench_<device>_<dtype>.csv)")
    args = ap.parse_args()

    device = pick_device(args.device)
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)
    model = build_model(device, dtype, args.checkpoint)
    prompt = torch.randint(0, vocab_size, (1, args.prompt_len), device=device)
    lengths = [int(x) for x in args.new_tokens.split(",")]
    assert args.prompt_len + max(lengths) <= max_seq_len, "sequence would exceed max_seq_len"
    n_max = max(lengths)

    # Sanity check: both paths must produce the same tokens.
    a = generate(model, prompt, 16, use_cache=False)
    b = generate(model, prompt, 16, use_cache=True)
    print("outputs identical with/without cache:", torch.equal(a, b))

    hw = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or platform.machine()
    print(f"device={device} ({hw})  dtype={args.dtype}  layers={n_layers} d_model={d_model}  "
          f"torch={torch.__version__}")
    cache_mb = model.new_kv_cache(1).nbytes() / 2**20  # preallocated: fixed size, batch 1

    rows = []
    print(f"{'new_tokens':>10} {'no_cache_s':>11} {'cache_s':>9} {'speedup':>8} "
          f"{'ms/tok_no':>10} {'ms/tok_yes':>11} {'cache_MB':>9}")
    for n in lengths:
        t_no = time_run(model, prompt, n, False, device, args.repeats)
        t_yes = time_run(model, prompt, n, True, device, args.repeats)
        row = dict(device=device, hardware=hw, dtype=args.dtype, new_tokens=n,
                   no_cache_s=round(t_no, 4), cache_s=round(t_yes, 4),
                   speedup=round(t_no / t_yes, 2),
                   ms_per_token_no_cache=round(1000 * t_no / n, 3),
                   ms_per_token_cache=round(1000 * t_yes / n, 3),
                   kv_cache_mb=round(cache_mb, 2))
        rows.append(row)
        print(f"{n:>10} {t_no:>11.3f} {t_yes:>9.3f} {t_no / t_yes:>7.2f}x "
              f"{row['ms_per_token_no_cache']:>10.2f} {row['ms_per_token_cache']:>11.2f} {cache_mb:>9.2f}")

    out = args.out or f"kv_bench_{device}_{args.dtype}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", out)

    if args.steps:
        step_rows = []
        print(f"\nPer-step latency (median of {max(args.repeats, 1)}), {n_max} new tokens")
        for use_cache in (False, True):
            times = per_step(model, prompt, n_max, use_cache, device, args.repeats)
            name = "cache" if use_cache else "no_cache"
            step_rows += [dict(mode=name, step=i, position=args.prompt_len + i, ms=round(ms, 4))
                          for i, ms in enumerate(times)]
            print(f"  {name:>8}: prefill {times[0]:7.2f} ms  decode mean {statistics.mean(times[1:]):6.2f} ms"
                  f"  slope {slope_ms_per_100(times, args.prompt_len):+6.3f} ms/100pos")
        steps_out = out[:-4] + "_steps.csv" if out.endswith(".csv") else out + "_steps.csv"
        with open(steps_out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(step_rows[0]))
            w.writeheader()
            w.writerows(step_rows)
        print("saved", steps_out)

    if args.profile:
        profile(model, prompt, n_max, device)


if __name__ == "__main__":
    main()
