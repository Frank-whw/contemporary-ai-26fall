"""Train one Seq2Seq model on Multi30k de->en and log curves, timing and gradient norms.

Example: python train.py --model trans_modern --seed 42
"""

import argparse
import csv
import json
import math
import random
import re
import time

import numpy as np
import torch
from torch import nn

from data import OUT_DIR, PAD, PairData, batches, build_tokenizer, load_splits
from decode import translate_split
from metrics import bleu
from models import MODELS, build_model, count_params

FAMILY_DEFAULTS = {
    "rnn": dict(lr=1e-3, dropout=0.3, epochs=100),
    "transformer": dict(lr=5e-4, dropout=0.1, epochs=50),
}
DECAY_REF = 400
DENSE_LOG_STEPS = 500
SPARSE_LOG_EVERY = 10


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, help="family default: RNN 100 (slower to converge), Transformer 50")
    p.add_argument("--layers", type=int, help="override encoder/decoder depth (Transformer stress test)")
    p.add_argument("--max-tokens", type=int, default=4096, help="padded tokens per batch (per side)")
    p.add_argument("--lr", type=float, help="peak learning rate (family default if omitted)")
    p.add_argument("--warmup", type=int, default=400, help="linear warmup steps; 0 = start at peak lr")
    p.add_argument("--dropout", type=float)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0, help="max grad norm; inf disables clipping")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--tf-min", type=float, default=1.0, help="teacher forcing ratio decays linearly 1.0 -> tf-min")
    p.add_argument("--tag", default="", help="suffix of the run directory, e.g. nowarmup")
    p.add_argument("--quick", action="store_true", help="512 train / 64 val pairs, 2 epochs")
    p.add_argument("--force", action="store_true", help="retrain even if the run already finished")
    args = p.parse_args(argv)
    family = "rnn" if args.model.startswith("rnn") else "transformer"
    for key, value in FAMILY_DEFAULTS[family].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.quick:
        args.epochs = 2
    args.run = f"{args.model}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    return args


def pick_device():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_at(step, peak, warmup):
    """Linear warmup over `warmup` steps, then inverse-sqrt decay anchored at DECAY_REF for every run."""
    warm = step / warmup if warmup > 0 else 1.0
    return peak * min(warm, math.sqrt(DECAY_REF / max(step, DECAY_REF)))


def grad_group(name):
    """Map a parameter name to a per-layer group used in the gradient-norm diagnostics."""
    if name.startswith("embed."):
        return "embed"
    m = re.match(r"(enc|dec)\.(\d+)\.", name)
    if m:
        return f"{m.group(1)}{m.group(2)}"
    m = re.match(r"(encoder|decoder)\.\w+_l(\d+)", name)
    if m:
        return f"{m.group(1)[:3]}{m.group(2)}"
    return name.split(".")[0]


def grad_norms(model, groups, names):
    """Per-group gradient L2 norms with a single device->host transfer."""
    sq = {g: [] for g in names}
    for name, p in model.named_parameters():
        if p.grad is not None:
            sq[groups[name]].append(p.grad.detach().float().pow(2).sum())
    return torch.stack([torch.stack(sq[g]).sum() for g in names]).sqrt().tolist()


@torch.no_grad()
def validation_loss(model, data, device, max_tokens, limit):
    model.eval()
    total, count = 0.0, 0
    for _, src, tgt in batches(data, max_tokens=max_tokens, shuffle=False, limit=limit):
        src, tgt = src.to(device), tgt.to(device)
        logits = model(src, tgt[:, :-1])
        total += nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=PAD, reduction="sum"
        ).item()
        count += (tgt[:, 1:] != PAD).sum().item()
    return total / count


def main(argv=None):
    args = parse_args(argv)
    out_dir = OUT_DIR / ("quick" if args.quick else "runs") / args.run
    if not args.force and (out_dir / "history.json").exists() and json.loads((out_dir / "history.json").read_text()).get("done"):
        print(f"skip {args.run}: already finished")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    seed_all(args.seed)

    splits = load_splits()
    tokenizer = build_tokenizer(splits["train"])
    train, val = PairData(splits["train"], tokenizer), PairData(splits["validation"], tokenizer)
    train_limit, val_limit = (512, 64) if args.quick else (None, None)

    overrides = {"dropout": args.dropout, **({"layers": args.layers} if args.layers else {})}
    model = build_model(args.model, **overrides).to(device)
    total_params, backbone_params = count_params(model)
    groups = {name: grad_group(name) for name, _ in model.named_parameters()}
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=args.label_smoothing)
    config = {**vars(args), "device": str(device), "torch": torch.__version__,
              "params_total": total_params, "params_backbone": backbone_params}
    if device.type == "cuda":
        config["gpu"] = torch.cuda.get_device_name(0)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config))

    step_file = (out_dir / "steps.csv").open("w", newline="")
    step_writer = csv.writer(step_file)
    group_names = sorted(set(groups.values()))
    step_writer.writerow(["step", "epoch", "lr", "loss", "grad_norm", "clipped", *group_names])

    history, step, best_bleu, train_seconds = [], 0, -1.0, 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        tf_ratio = 1.0 - (1.0 - args.tf_min) * (epoch - 1) / max(args.epochs - 1, 1)
        loss_sum, tok_count, src_count, clipped = (torch.zeros((), device=device) for _ in range(4))
        n_batches = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sync(device)
        start = time.perf_counter()
        for _, src, tgt in batches(train, max_tokens=args.max_tokens, shuffle=True, seed=args.seed * 1000 + epoch,
                                   limit=train_limit):
            step += 1
            lr = lr_at(step, args.lr, args.warmup)
            for group in optimizer.param_groups:
                group["lr"] = lr
            src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            logits = model(src, tgt[:, :-1], tf_ratio=tf_ratio)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            log_now = step <= DENSE_LOG_STEPS or step % SPARSE_LOG_EVERY == 0
            norms = grad_norms(model, groups, group_names) if log_now else None
            total_norm = nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            clipped += (total_norm > args.clip).float()
            optimizer.step()
            n_tok = (tgt[:, 1:] != PAD).sum()
            loss_sum += loss.detach() * n_tok
            tok_count += n_tok
            src_count += (src != PAD).sum()
            n_batches += 1
            if log_now:
                gn = total_norm.item()
                step_writer.writerow([step, epoch, f"{lr:.6g}", f"{loss.item():.5f}", f"{gn:.5f}",
                                      int(gn > args.clip), *(f"{v:.5f}" for v in norms)])
        sync(device)
        epoch_seconds = time.perf_counter() - start
        loss_sum, tok_count, src_count, clipped = (t.item() for t in (loss_sum, tok_count, src_count, clipped))
        train_seconds += epoch_seconds
        peak_mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None

        val_loss = validation_loss(model, val, device, 12000, val_limit)
        hyps = translate_split(model, val, tokenizer, device, limit=val_limit)
        val_scores = bleu(hyps, val.tgt_text[: len(hyps)])
        row = {
            "epoch": epoch, "step": step, "lr": lr, "tf_ratio": tf_ratio,
            "train_loss": loss_sum / tok_count, "val_loss": val_loss, "val_ppl": math.exp(val_loss),
            "val_bleu4": val_scores["bleu4"], "val_len_ratio": val_scores["len_ratio"],
            "epoch_seconds": epoch_seconds, "wall_seconds": train_seconds,
            "tgt_tokens_per_s": tok_count / epoch_seconds, "all_tokens_per_s": (tok_count + src_count) / epoch_seconds,
            "clip_ratio": clipped / n_batches, "peak_mem_mib": peak_mem,
        }
        history.append(row)
        if row["val_bleu4"] > best_bleu:
            best_bleu = row["val_bleu4"]
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch}, out_dir / "best.pt")
        step_file.flush()
        (out_dir / "history.json").write_text(json.dumps({"config": config, "epochs": history, "done": False}, indent=2))
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)

    step_file.close()
    best = max(history, key=lambda r: r["val_bleu4"])
    summary = {"best_epoch": best["epoch"], "best_val_bleu4": best["val_bleu4"],
               "mean_epoch_seconds": float(np.mean([r["epoch_seconds"] for r in history])),
               "mean_tgt_tokens_per_s": float(np.mean([r["tgt_tokens_per_s"] for r in history])),
               "max_peak_mem_mib": max((r["peak_mem_mib"] or 0) for r in history)}
    (out_dir / "history.json").write_text(
        json.dumps({"config": config, "epochs": history, "summary": summary, "done": True}, indent=2)
    )
    print("summary", json.dumps(summary))


if __name__ == "__main__":
    main()
