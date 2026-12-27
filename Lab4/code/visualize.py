"""Vector figures and case candidates, read exclusively from outputs/ (no training or decoding here).

python visualize.py            # figures -> ../report/figures/*.pdf, cases -> outputs/cases.json
python visualize.py --quick    # same pipeline on outputs/quick
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from data import LAB_DIR, OUT_DIR  # noqa: E402
from models import MODELS  # noqa: E402

SEEDS = (42, 43, 44)
LABEL = {"rnn_vanilla": "M1 LSTM", "rnn_attn": "M2 LSTM+Attn", "trans_postln": "M3 Post-LN",
         "trans_modern": "M4 Pre-LN/RoPE"}
COLOR = {"rnn_vanilla": "#8c8c8c", "rnn_attn": "#d1802c", "trans_postln": "#3a6ea5", "trans_modern": "#4f9a5b"}
GRID_ORDER = [(1, 0.0), (4, 0.0), (4, 0.6), (4, 1.0), (8, 0.0), (8, 0.6), (8, 1.0)]
ATTN_IDX = 13  # test index of the verb-final relative clause shown in Fig. 3

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4, "lines.linewidth": 1.1,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


class Outputs:
    def __init__(self, root):
        self.root = root
        self.runs_dir = root / "runs" if (root / "runs").exists() else root

    def history(self, run):
        return json.loads((self.runs_dir / run / "history.json").read_text())["epochs"]

    def steps(self, run):
        with (self.runs_dir / run / "steps.csv").open() as f:
            rows = list(csv.DictReader(f))
        return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}

    def metrics(self, run):
        return json.loads((self.root / "eval" / run / "metrics.json").read_text())

    def hyps(self, run, name="greedy"):
        with (self.root / "eval" / run / f"hyps_{name}.csv").open() as f:
            return list(csv.DictReader(f))

    def has(self, run):
        return (self.runs_dir / run / "history.json").exists()

    def seeds(self, model):
        return [f"{model}_s{s}" for s in SEEDS if self.has(f"{model}_s{s}")]


def top_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.0))


def band(ax, x, values, color, label):
    values = np.array(values)
    mean = values.mean(0)
    ax.plot(x, mean, color=color, label=label)
    if len(values) > 1:
        std = values.std(0, ddof=1)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2, linewidth=0)


def fig_training(out, dest):
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.85))
    for model in MODELS:
        runs = out.seeds(model)
        if not runs:
            continue
        hist = [out.history(r) for r in runs]
        n = min(len(h) for h in hist)
        epochs = np.arange(1, n + 1)
        band(axes[0], epochs, [[e["train_loss"] for e in h[:n]] for h in hist], COLOR[model], LABEL[model])
        band(axes[1], epochs, [[e["val_bleu4"] for e in h[:n]] for h in hist], COLOR[model], LABEL[model])
        wall = np.mean([[e["wall_seconds"] for e in h[:n]] for h in hist], 0)
        band(axes[2], wall, [[e["val_bleu4"] for e in h[:n]] for h in hist], COLOR[model], LABEL[model])
    axes[0].set(xlabel="epoch", ylabel="train CE (label-smoothed)", title="(a) training loss")
    axes[1].set(xlabel="epoch", ylabel="val BLEU-4", title="(b) validation BLEU-4")
    axes[2].set(xlabel="training wall-clock (s)", ylabel="val BLEU-4", title="(c) BLEU-4 vs. time")
    axes[0].legend(frameon=False, loc="upper right")
    bench_path = out.root / "bench_length.json"
    if bench_path.exists():
        rows = json.loads(bench_path.read_text())["rows"]
        for model in MODELS:
            pts = sorted((r["length"], r["tgt_tokens_per_s"]) for r in rows if r["model"] == model)
            axes[3].plot(*zip(*pts), marker="o", ms=2.5, color=COLOR[model], label=LABEL[model])
        axes[3].set_xscale("log", base=2)
        axes[3].set_yscale("log")
        axes[3].axvline(15, color="k", lw=0.6, ls=":")
        axes[3].text(16.5, axes[3].get_ylim()[0] * 1.06, "Multi30k mean", fontsize=5.5, va="bottom")
        axes[3].set(xlabel="sequence length L (tokens)", ylabel="train tokens / s", title="(d) throughput vs. L")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(dest / "fig1_training.pdf")
    plt.close(fig)


def fig_buckets(out, dest):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.9))
    labels = None
    for model in MODELS:
        runs = out.seeds(model)
        if not runs:
            continue
        buckets = [out.metrics(r)["buckets"] for r in runs]
        labels = [f"{b['bucket']}\n(n={b['n']})" for b in buckets[0]]
        x = np.arange(len(labels))
        for ax, key in zip(axes, ("bleu4", "bertscore_f1")):
            if key not in buckets[0][0]:
                continue
            vals = np.array([[b[key] for b in bs] for bs in buckets])
            err = vals.std(0, ddof=1) if len(vals) > 1 else None
            ax.errorbar(x, vals.mean(0), yerr=err, marker="o", ms=3, capsize=2, color=COLOR[model], label=LABEL[model])
    for ax, title in zip(axes, ("(a) test BLEU-4 by source length", "(b) test BERTScore F1 by source length")):
        ax.set_xticks(range(len(labels)), labels)
        ax.set(xlabel="source length (BPE tokens)", title=title)
    axes[0].set_ylabel("corpus BLEU-4")
    axes[1].set_ylabel("mean BERTScore F1")
    top_legend(fig, axes[0])
    fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, 0.9))
    fig.savefig(dest / "fig2_buckets.pdf")
    plt.close(fig)


def clean(tok):
    return tok.replace("\u2581", "")


def heat(ax, mat, src, tgt, title):
    mat = np.array(mat)
    ax.imshow(mat, cmap="Greys", vmin=0, vmax=max(mat.max(), 1e-6), aspect="auto")
    ax.set_xticks(range(len(src)), [clean(t) for t in src], rotation=60, ha="right", fontsize=6)
    ax.set_yticks(range(len(tgt)), [clean(t) for t in tgt], fontsize=6)
    ax.grid(False)
    ax.set_title(title)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.4)


def fig_attention(out, dest, idx=ATTN_IDX):
    path_m2 = out.root / "eval" / "rnn_attn_s42" / "attention.json"
    path_m4 = out.root / "eval" / "trans_modern_s42" / "attention.json"
    if not path_m2.exists() or not path_m4.exists():
        print("skip fig_attention: missing", path_m2 if not path_m2.exists() else path_m4)
        return
    m2 = {a["idx"]: a for a in json.loads(path_m2.read_text())}
    m4 = {a["idx"]: a for a in json.loads(path_m4.read_text())}
    if idx not in m2 or idx not in m4:
        return
    a2, a4 = m2[idx], m4[idx]
    rows = max(len(a2["out_tokens"]), len(a4["out_tokens"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.12 * rows + 0.95))
    heat(axes[0], a2["attn"], a2["src_tokens"], a2["out_tokens"], "(a) M2 additive attention")
    last = np.array(a4["attn_layers"])[-1]
    heat(axes[1], last, a4["src_tokens"], a4["out_tokens"], "(b) M4 cross-attention, last layer (mean of 4 heads)")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(dest / "fig3_attention.pdf")
    plt.close(fig)


def smooth(y, k):
    if k <= 1 or len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def fig_gradients(out, dest):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.95))
    for model, ls in (("rnn_vanilla", "-"), ("rnn_attn", "--")):
        run = f"{model}_s42"
        if not out.has(run):
            continue
        s = out.steps(run)
        dense = s["step"] > 500
        for group, alpha in (("enc0", 1.0), ("dec1", 0.55)):
            if group in s:
                axes[0].plot(smooth(s["step"][dense], 20), smooth(s[group][dense], 20), ls=ls, color=COLOR[model],
                             alpha=alpha, label=f"{LABEL[model].split()[0]} {group}")
    axes[0].set_yscale("log")
    axes[0].set(xlabel="step", ylabel="grad L2 norm (pre-clip)", title="(a) LSTM layer gradients")
    axes[0].legend(frameon=False, ncol=2, fontsize=5.8)

    stress = [("trans_postln_s42_deep_noclip_lr1e-3", "Post-LN, warmup", COLOR["trans_postln"], "-"),
              ("trans_postln_s42_deep_noclip_nowarm_lr1e-3", "Post-LN, no warmup", COLOR["trans_postln"], ":"),
              ("trans_modern_s42_deep_noclip_lr1e-3", "Pre-LN, warmup", COLOR["trans_modern"], "-"),
              ("trans_modern_s42_deep_noclip_nowarm_lr1e-3", "Pre-LN, no warmup", COLOR["trans_modern"], ":")]
    for run, label, color, ls in stress:
        if not out.has(run):
            continue
        s = out.steps(run)
        early = s["step"] <= 500
        bottom = np.sqrt(s["enc0"][early] ** 2 + s["dec0"][early] ** 2)
        axes[1].plot(smooth(s["step"][early], 10), np.maximum(smooth(bottom, 10), 1e-5), color=color, ls=ls,
                     label=label)
        h = out.history(run)
        axes[2].plot([e["epoch"] for e in h], [e["val_bleu4"] for e in h], color=color, ls=ls, label=label)
    axes[1].set_yscale("log")
    axes[1].set(xlabel="step", ylabel="grad norm of enc0+dec0", title="(b) bottom-layer gradients, 6+6 layers")
    axes[2].set(xlabel="epoch", ylabel="val BLEU-4", title="(c) validation BLEU-4, 6+6 layers")
    axes[2].legend(frameon=False, loc="center right")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(dest / "fig4_gradients.pdf")
    plt.close(fig)


def fig_decoding(out, dest):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.95))
    ticks = [f"b{b}\n\u03b1{a:g}" for b, a in GRID_ORDER]
    for model in MODELS:
        run = f"{model}_s42"
        if not (out.root / "eval" / run / "metrics.json").exists():
            continue
        grid = {(g["beam"], g["alpha"]): g for g in out.metrics(run).get("grid", [])}
        keys = [k for k in GRID_ORDER if k in grid]
        if not keys:
            continue
        x = [GRID_ORDER.index(k) for k in keys]
        base = grid[(1, 0.0)]["bleu4"]
        axes[0].plot(x, [grid[k]["bleu4"] - base for k in keys], marker="o", ms=2.5, color=COLOR[model], label=LABEL[model])
        axes[1].plot(x, [grid[k]["len_ratio"] for k in keys], marker="o", ms=2.5, color=COLOR[model])
        axes[2].plot(x, [grid[k]["decode_seconds"] for k in keys], marker="o", ms=2.5, color=COLOR[model])
    axes[1].axhline(1.0, color="k", lw=0.6, ls=":")
    for ax, (ylabel, title) in zip(axes, (("\u0394 BLEU-4 vs. greedy", "(a) BLEU-4 gain"),
                                          ("hyp / ref length", "(b) length ratio"),
                                          ("seconds / 1000 sentences", "(c) decoding time"))):
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set(ylabel=ylabel, title=title)
    axes[0].axhline(0.0, color="k", lw=0.6, ls=":")
    top_legend(fig, axes[0])
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.9))
    fig.savefig(dest / "fig5_decoding.pdf")
    plt.close(fig)


def repeated_ngram(text, n=2):
    words = text.split()
    grams = Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return any(c > 1 for c in grams.values())


def export_cases(out):
    """Rule-based candidates; the report table is filled by hand from these real rows."""
    if not all((out.root / "eval" / f"{m}_s42" / "hyps_greedy.csv").exists() for m in MODELS):
        return
    g = {m: out.hyps(f"{m}_s42") for m in MODELS}
    cases = {"m1_long_fail": [], "low_bleu_high_bert": [], "beam_fixes_greedy": []}
    for i, row in enumerate(g["trans_modern"]):
        src_len = int(row["src_len"])
        b = {m: float(g[m][i]["bleu4"]) for m in MODELS}
        if src_len >= 19 and b["rnn_vanilla"] < 15 and b["rnn_attn"] > 45 and b["trans_modern"] > 45:
            cases["m1_long_fail"].append({"idx": i, "src": row["src"], "ref": row["ref"],
                                          **{m: g[m][i]["hyp"] for m in MODELS}, "bleu4": b})
        if "bertscore_f1" in row and float(row["bleu4"]) < 15 and float(row["bertscore_f1"]) > 0.9:
            cases["low_bleu_high_bert"].append({"idx": i, "src": row["src"], "ref": row["ref"], "hyp": row["hyp"],
                                                "bleu4": float(row["bleu4"]), "bertscore": float(row["bertscore_f1"])})
    for model in ("rnn_vanilla", "rnn_attn", "trans_modern"):
        path = out.root / "eval" / f"{model}_s42" / "hyps_b4_a0.6.csv"
        if not path.exists():
            continue
        beam = out.hyps(f"{model}_s42", "b4_a0.6")
        for i, (gr, bm) in enumerate(zip(g[model], beam)):
            short = len(gr["hyp"].split()) < 0.7 * len(gr["ref"].split())
            if (repeated_ngram(gr["hyp"]) or short) and not repeated_ngram(bm["hyp"]) \
                    and float(bm["bleu4"]) > float(gr["bleu4"]) + 20:
                cases["beam_fixes_greedy"].append({"model": model, "idx": i, "src": gr["src"], "ref": gr["ref"],
                                                   "greedy": gr["hyp"], "beam4": bm["hyp"],
                                                   "bleu4_greedy": float(gr["bleu4"]), "bleu4_beam": float(bm["bleu4"])})
    (out.root / "cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False))
    print({k: len(v) for k, v in cases.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    out = Outputs(OUT_DIR / "quick" if args.quick else OUT_DIR)
    dest = LAB_DIR / "report" / ("figures_quick" if args.quick else "figures")
    dest.mkdir(parents=True, exist_ok=True)
    for fn in (fig_training, fig_buckets, fig_attention, fig_gradients, fig_decoding):
        fn(out, dest)
        print("ok", fn.__name__)
    export_cases(out)
    print("figures ->", dest)


if __name__ == "__main__":
    main()
