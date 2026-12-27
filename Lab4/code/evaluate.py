"""Test-set evaluation of trained runs and aggregation into outputs/summary.json.

python evaluate.py --runs rnn_attn_s42 trans_modern_s42 --grid --attn   # per-run evaluation
python evaluate.py --summarize                                          # tables for plots / report
"""

import argparse
import csv
import json
import re
import statistics
import time

import torch

from data import BOS, EOS, OUT_DIR, PairData, build_tokenizer, load_splits
from decode import greedy, translate_split
from metrics import all_metrics, bleu
from models import MODELS, build_model
from train import pick_device, sync

SEEDS = (42, 43, 44)
GRID = [(1, 0.0)] + [(b, a) for b in (4, 8) for a in (0.0, 0.6, 1.0)]
QUICK_GRID = [(1, 0.0), (4, 0.0), (4, 0.6)]
BUCKETS = ((0, 10, "<=10"), (11, 14, "11-14"), (15, 18, "15-18"), (19, 10**9, ">=19"))
CLAUSE = re.compile(r",\s(der|die|das|dem|den|deren|dessen|wo|während|weil|als|wie|dass|um)\s")


def out_root(quick):
    return OUT_DIR / "quick" if quick else OUT_DIR


def run_dir_of(run, quick):
    return out_root(quick) / ("" if quick else "runs") / run


def load_model(run_dir, device):
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    overrides = {"dropout": cfg["dropout"], **({"layers": cfg["layers"]} if cfg.get("layers") else {})}
    model = build_model(cfg["model"], **overrides).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg, ckpt["epoch"]


def decode_timed(model, test, tokenizer, device, beam, alpha, limit):
    sync(device)
    start = time.perf_counter()
    hyps = translate_split(model, test, tokenizer, device, beam=beam, alpha=alpha, limit=limit)
    sync(device)
    return hyps, time.perf_counter() - start


def bucket_scores(test, hyps, per_bert):
    rows = []
    for lo, hi, label in BUCKETS:
        idx = [i for i in range(len(hyps)) if lo <= len(test.src[i]) <= hi]
        if not idx:
            continue
        row = {"bucket": label, "n": len(idx), **bleu([hyps[i] for i in idx], [test.tgt_text[i] for i in idx])}
        if per_bert:
            row["bertscore_f1"] = sum(per_bert[i] for i in idx) / len(idx)
        rows.append(row)
    return rows


def write_hyps(path, test, hyps, per):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "src_len", "src", "ref", "hyp", *per])
        for i, h in enumerate(hyps):
            w.writerow([i, len(test.src[i]), test.src_text[i], test.tgt_text[i], h, *(f"{per[k][i]:.4f}" for k in per)])


@torch.no_grad()
def export_attention(model, cfg, test, tokenizer, device, indices):
    out = []
    for i in indices:
        src = torch.tensor([[*test.src[i], EOS]], device=device)
        hyp = greedy(model, src)[0]
        tgt_in = torch.tensor([[BOS, *hyp]], device=device)
        _, attn = model(src, tgt_in, return_attn=True)
        item = {"idx": i, "src": test.src_text[i], "ref": test.tgt_text[i], "hyp": tokenizer.decode(hyp),
                "src_tokens": [tokenizer.id_to_token(t) for t in src[0].tolist()],
                "out_tokens": [tokenizer.id_to_token(t) for t in hyp] + ["<eos>"]}
        if cfg["model"].startswith("rnn"):
            item["attn"] = attn[0].tolist()  # (T, S)
        else:
            item["attn_layers"] = attn[:, 0].mean(1).tolist()  # (L, T, S), heads averaged
            item["attn_last_heads"] = attn[-1, 0].tolist()  # (H, T, S)
        out.append(item)
    return out


def attention_candidates(test, quick):
    picks = [0] + [i for i, s in enumerate(test.src_text) if i and CLAUSE.search(s) and 8 <= len(test.src[i]) <= 22]
    return picks[: 2 if quick else 40]


def evaluate_run(run, args, test, tokenizer, device):
    run_dir = run_dir_of(run, args.quick)
    dest = out_root(args.quick) / "eval" / run
    if (dest / "metrics.json").exists() and not args.force:
        print(f"skip {run}: evaluated")
        return
    dest.mkdir(parents=True, exist_ok=True)
    model, cfg, best_epoch = load_model(run_dir, device)
    limit = 64 if args.quick else None
    test_refs = test.tgt_text[:limit] if limit else test.tgt_text
    translate_split(model, test, tokenizer, device, beam=4, alpha=0.6, limit=64)  # untimed kernel warm-up

    hyps, seconds = decode_timed(model, test, tokenizer, device, 1, 0.0, limit)
    metrics, per = all_metrics(hyps, test_refs, with_bertscore=not args.no_bertscore)
    result = {"run": run, "model": cfg["model"], "seed": cfg["seed"], "tag": cfg["tag"], "best_epoch": best_epoch,
              "greedy": {**metrics, "decode_seconds": seconds}}
    write_hyps(dest / "hyps_greedy.csv", test, hyps, per)
    result["buckets"] = bucket_scores(test, hyps, per.get("bertscore_f1"))

    if args.grid:
        result["grid"] = []
        for beam, alpha in QUICK_GRID if args.quick else GRID:
            if (beam, alpha) == (1, 0.0):
                row, g_hyps = {**metrics, "decode_seconds": seconds}, hyps
            else:
                g_hyps, g_seconds = decode_timed(model, test, tokenizer, device, beam, alpha, limit)
                g_metrics, g_per = all_metrics(g_hyps, test_refs, with_bertscore=not args.no_bertscore)
                row = {**g_metrics, "decode_seconds": g_seconds}
                write_hyps(dest / f"hyps_b{beam}_a{alpha}.csv", test, g_hyps, g_per)
            row.update(beam=beam, alpha=alpha, mean_hyp_words=sum(len(h.split()) for h in g_hyps) / len(g_hyps))
            result["grid"].append(row)
            print(f"  {run} beam={beam} alpha={alpha}: bleu4={row['bleu4']:.2f} "
                  f"len_ratio={row['len_ratio']:.3f} t={row['decode_seconds']:.2f}s", flush=True)

    if args.attn and cfg["model"] in ("rnn_attn", "trans_postln", "trans_modern"):
        items = export_attention(model, cfg, test, tokenizer, device, attention_candidates(test, args.quick))
        (dest / "attention.json").write_text(json.dumps(items))

    (dest / "metrics.json").write_text(json.dumps(result, indent=2))
    g = result["greedy"]
    print(f"{run}: bleu1={g['bleu1']:.2f} bleu2={g['bleu2']:.2f} bleu4={g['bleu4']:.2f} "
          f"rougeL={g['rougeL']:.4f} bertscore={g.get('bertscore_f1', float('nan')):.4f}", flush=True)


def mean_std(values):
    return {"mean": statistics.fmean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "n": len(values), "values": values}


def train_summary(history):
    epochs = history["epochs"]
    steady = epochs[1:] or epochs  # epoch 1 includes CUDA/cuDNN kernel warm-up
    return {"best_epoch": history["summary"]["best_epoch"], "best_val_bleu4": history["summary"]["best_val_bleu4"],
            "median_epoch_seconds": statistics.median(r["epoch_seconds"] for r in steady),
            "median_tgt_tokens_per_s": statistics.median(r["tgt_tokens_per_s"] for r in steady),
            "median_all_tokens_per_s": statistics.median(r["all_tokens_per_s"] for r in steady),
            "peak_mem_mib": max((r["peak_mem_mib"] or 0) for r in epochs),
            "total_train_seconds": epochs[-1]["wall_seconds"],
            "params_total": history["config"]["params_total"],
            "params_backbone": history["config"]["params_backbone"]}


def summarize(quick):
    root = out_root(quick)
    evals = {p.parent.name: json.loads(p.read_text()) for p in sorted((root / "eval").glob("*/metrics.json"))}
    runs = {}
    for name, ev in evals.items():
        history = json.loads((run_dir_of(name, quick) / "history.json").read_text())
        runs[name] = {"eval": ev, "train": train_summary(history)}
    keys = ("bleu1", "bleu2", "bleu4", "rougeL", "bertscore_f1", "len_ratio")
    main = {}
    for model in MODELS:
        members = [runs[f"{model}_s{s}"] for s in SEEDS if f"{model}_s{s}" in runs]
        if not members:
            continue
        row = {k: mean_std([m["eval"]["greedy"][k] for m in members]) for k in keys if k in members[0]["eval"]["greedy"]}
        for k in ("best_val_bleu4", "median_epoch_seconds", "median_tgt_tokens_per_s", "peak_mem_mib",
                  "total_train_seconds", "best_epoch"):
            row[k] = mean_std([m["train"][k] for m in members])
        row["params_total"] = members[0]["train"]["params_total"]
        row["params_backbone"] = members[0]["train"]["params_backbone"]
        main[model] = row
    ablations = {name: {"greedy": r["eval"]["greedy"], "train": r["train"], "tag": r["eval"]["tag"]}
                 for name, r in runs.items() if r["eval"]["tag"] or name.endswith("_s42")}
    summary = {"main": main, "ablations": ablations, "runs": runs}
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    with (root / "main_results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "params_total", "params_backbone", *(f"{k}_{s}" for k in keys for s in ("mean", "std"))])
        for model, row in main.items():
            w.writerow([model, row["params_total"], row["params_backbone"],
                        *(f"{row[k][s]:.4f}" if k in row else "" for k in keys for s in ("mean", "std"))])
    print(json.dumps({m: {k: round(v["mean"], 3) for k, v in r.items() if isinstance(v, dict)} for m, r in main.items()},
                     indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--grid", action="store_true", help="beam size x length penalty sweep")
    p.add_argument("--attn", action="store_true", help="export cross-attention maps of clause candidates")
    p.add_argument("--no-bertscore", action="store_true")
    p.add_argument("--quick", action="store_true", help="first 64 test pairs, reduced grid")
    p.add_argument("--force", action="store_true")
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.runs:
        device = pick_device()
        splits = load_splits()
        tokenizer = build_tokenizer(splits["train"])
        test = PairData(splits["test"], tokenizer)
        for run in args.runs:
            evaluate_run(run, args, test, tokenizer, device)
    if args.summarize:
        summarize(args.quick)


if __name__ == "__main__":
    main()
