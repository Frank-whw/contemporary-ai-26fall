"""Training-step throughput versus sequence length on synthetic batches (no dataset needed).

Each batch holds a fixed budget of TOKENS source tokens (and as many target tokens), so only the
sequence length L changes: the LSTMs need L sequential steps, attention needs one L x L product.
"""

import argparse
import json
import time

import torch
from torch import nn

from data import BOS, EOS, OUT_DIR, VOCAB_SIZE
from models import MODELS, build_model
from train import pick_device, sync

TOKENS = 16384
LENGTHS = (16, 32, 64, 128, 256)


def bench(name, length, device, steps, warmup):
    torch.manual_seed(0)
    model = build_model(name).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    b = max(TOKENS // length, 1)
    src = torch.randint(4, VOCAB_SIZE, (b, length), device=device)
    tgt = torch.randint(4, VOCAB_SIZE, (b, length + 1), device=device)
    src[:, -1], tgt[:, 0] = EOS, BOS
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(warmup + steps):
        sync(device)
        if device.type == "cuda":
            start_ev, end_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start_ev.record()
        else:
            start_t = time.perf_counter()
        logits = model(src, tgt[:, :-1])
        loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if device.type == "cuda":
            end_ev.record()
        sync(device)
        if i >= warmup:
            times.append(start_ev.elapsed_time(end_ev) / 1000 if device.type == "cuda" else time.perf_counter() - start_t)
    step = sorted(times)[len(times) // 2] if times else float("nan")
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    return {"model": name, "length": length, "batch": b, "step_seconds": step,
            "tgt_tokens_per_s": b * length / step, "peak_mem_mib": peak}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    device = pick_device()
    lengths = LENGTHS[:2] if args.quick else LENGTHS
    rows = []
    for length in lengths:
        for name in MODELS:
            row = bench(name, length, device, 3 if args.quick else args.steps, 1 if args.quick else args.warmup)
            rows.append(row)
            print(json.dumps(row), flush=True)
    out = OUT_DIR / ("quick" if args.quick else "") / "bench_length.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": str(device), "tokens_per_batch": TOKENS, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
