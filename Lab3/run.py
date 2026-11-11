"""Lab 3 entry point. Run from the repository root or from Lab3/."""

import argparse
import fcntl
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from src.artifacts import write_summary
from src.data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SCRATCH_MEAN,
    SCRATCH_STD,
    SEED,
    cifar10,
    split_indices,
)
from src.eval import evaluate_config
from src.plot import plot_all
from src.train import CONFIGS, QUICK_BATCHES, checkpoint_path, choose_device, train_config

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
FIGURES = ROOT / "report" / "figures"
SELECTION = "三个配置在测试前固定；各自取验证准确率最高的 checkpoint；三个测试结果都报告。"


def read_summary(path, quick):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {
        "mode": "quick" if quick else "full",
        "selection_rule": SELECTION,
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("torch", "torchvision", "numpy",
                                                "scikit-learn", "matplotlib")},
        },
        "platform": platform.platform(),
        "seed": SEED,
        "split": {"train": 45000, "validation": 5000, "validation_per_class": 500},
        "preprocessing": {
            "train_crop": {"size": 32, "padding": 4},
            "train_horizontal_flip_probability": 0.5,
            "scratch": {"input_size": 32, "mean": SCRATCH_MEAN, "std": SCRATCH_STD,
                        "dropout": 0.3},
            "resnet": {"input_size": 224, "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                       "weights": "IMAGENET1K_V1"},
        },
        "loss": "CrossEntropyLoss",
        "optimizer": "SGD",
        "scheduler": "CosineAnnealingLR",
        "weight_decay_on": "trainable parameters with ndim == 2",
        "configurations": {},
    }


def train_all(outputs, summary, device, *, quick, workers):
    configurations = summary["configurations"]
    pending = [name for name in CONFIGS if name not in configurations]
    if not pending:
        return
    dataset = cifar10(DATA, train=True)
    train_indices, val_indices = split_indices(dataset.targets, OUTPUTS / "split_indices.npz")
    for name in pending:
        configurations[name] = train_config(
            name, dataset, train_indices, val_indices, outputs, device,
            quick=quick, workers=workers,
        )
        write_summary(outputs / "summary.json", summary)


def test_all(outputs, summary, device, *, quick, workers):
    configurations = summary["configurations"]
    for name in CONFIGS:
        if name not in configurations or not (outputs / f"history_{name}.csv").is_file():
            raise ValueError(f"缺少已完成的训练配置 {name}。请先运行 train。")
        if (not (outputs / f"test_preds_{name}.csv").exists()
                and not checkpoint_path(outputs, name).is_file()):
            raise ValueError(f"缺少 {name} 的 checkpoint。请用新的输出目录重新训练。")

    needs_data = any(
        not (outputs / f"test_preds_{name}.csv").exists()
        or not (outputs / f"wrong_examples_{name}.png").exists()
        for name in CONFIGS
    )
    dataset = cifar10(DATA, train=quick) if needs_data else None
    if quick:
        with np.load(OUTPUTS / "split_indices.npz", allow_pickle=False) as split:
            val_indices = split["val"]
        summary["evaluation_split"] = "disjoint validation batches from official training split"
    else:
        summary["evaluation_split"] = "official CIFAR-10 test split"

    for name in CONFIGS:
        config = configurations[name]
        batch_size = config["config"]["batch_size_used"]
        if quick:
            start = QUICK_BATCHES * CONFIGS[name].batch_size
            indices = val_indices[start:start + QUICK_BATCHES * batch_size]
        else:
            indices = np.arange(10000)
        config["evaluation"] = evaluate_config(
            name, dataset, indices, outputs, device, batch_size=batch_size, workers=workers,
        )
        write_summary(outputs / "summary.json", summary)
        print(f"{name} {'quick' if quick else 'test'}  "
              f"{config['evaluation']['accuracy']:.2%}  n={len(indices)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("stage", nargs="?", choices=("train", "test", "plot"))
    modes.add_argument("--quick", action="store_true")
    modes.add_argument("--all", action="store_true")
    modes.add_argument("--plot", action="store_true")
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers (default: 2)")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")

    outputs = OUTPUTS / "quick" if args.quick else OUTPUTS
    figures = outputs / "figures" if args.quick else FIGURES
    pipeline = args.quick or args.all
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    try:
        with (OUTPUTS / ".run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(1, "另一个 Lab 3 进程正在写入 outputs。\n")
            if args.stage == "plot" or args.plot:
                plot_all(outputs, figures)
                return 0

            device = choose_device()
            torch.hub.set_dir(str(DATA / "torch-hub"))
            print(f"device={device} workers={args.workers}", flush=True)
            summary = read_summary(outputs / "summary.json", args.quick)
            if pipeline or args.stage == "train":
                train_all(outputs, summary, device, quick=args.quick, workers=args.workers)
            if pipeline or args.stage == "test":
                test_all(outputs, summary, device, quick=args.quick, workers=args.workers)
            if pipeline:
                plot_all(outputs, figures)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
