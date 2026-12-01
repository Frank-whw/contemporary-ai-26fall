"""Render report plots from saved metrics and annotated example sheets."""

import csv
import shutil

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .artifacts import atomic_path
from .data import CLASSES
from .train import CONFIGS, SUPPLEMENT

plt.rcParams.update({
    "font.sans-serif": ["Arial Unicode MS", "Heiti TC", "PingFang SC",
                        "Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
})


def save_figure(figure, destination):
    with atomic_path(destination) as temporary:
        figure.savefig(temporary, format="png", dpi=170, bbox_inches="tight")
    plt.close(figure)


def wrong_examples(dataset, predictions, confusions, name, destination):
    pairs = [(count, true, pred) for true, row in enumerate(confusions)
             for pred, count in enumerate(row) if true != pred and count]
    pairs.sort(key=lambda pair: (-pair[0], pair[1], pair[2]))
    rows, columns = (4, 6) if name == "scratch" else (2, 4)
    pairs = pairs[:rows]
    if not pairs:
        figure, axis = plt.subplots(figsize=(5, 1.5))
        axis.axis("off")
        axis.text(0.5, 0.5, "此组评估没有错例", ha="center", va="center")
        save_figure(figure, destination)
        return

    indices, labels, guesses, probabilities = predictions
    figure, axes = plt.subplots(
        len(pairs), columns, squeeze=False, figsize=(columns * 1.7, len(pairs) * 1.8),
        layout="constrained",
    )
    figure.suptitle(f"{name} 错例（真实类别 → 预测类别）")
    for axes_row, (count, true, pred) in zip(axes, pairs):
        matching = np.flatnonzero((labels == true) & (guesses == pred))[:columns]
        for axis in axes_row:
            axis.axis("off")
        for axis, position in zip(axes_row, matching):
            axis.imshow(dataset.data[indices[position]], interpolation="nearest")
            axis.set_title(
                f"{CLASSES[true]} → {CLASSES[pred]}  {probabilities[position]:.1%}\n"
                f"#{indices[position]}",
                fontsize=9,
            )
        axes_row[0].set_title(
            axes_row[0].get_title() + f"  ·  共 {count} 张", fontsize=9
        )
    save_figure(figure, destination)


def plot_history(histories, metric, title, destination, *, scratch):
    if scratch:
        rows = histories["scratch"]
        series = [("训练集", rows, f"train_{metric}"), ("验证集", rows, f"val_{metric}")]
    else:
        series = [(name, histories[name], f"val_{metric}") for name in CONFIGS if name != "scratch"]
    plot_series(series, metric, title, destination)


def plot_series(series, metric, title, destination):
    figure, axis = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    scale = 100 if metric == "accuracy" else 1
    for label, rows, field, *color in series:
        axis.plot(
            [int(row["epoch"]) for row in rows], [float(row[field]) * scale for row in rows],
            marker="o", markersize=3, label=label, color=color[0] if color else None,
            linestyle="--" if field.startswith("train_") else "-",
        )
    axis.set_title(title)
    axis.set_xlabel("轮次")
    axis.set_ylabel("准确率（%）" if metric == "accuracy" else "交叉熵")
    axis.grid(alpha=0.25)
    axis.legend()
    save_figure(figure, destination)


def plot_confusion(matrix, name, destination):
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix, row_totals, out=np.zeros(matrix.shape, dtype=float), where=row_totals != 0
    )
    figure, axis = plt.subplots(figsize=(7.6, 6.4), layout="constrained")
    heatmap = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(CLASSES)), CLASSES)
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set_xlabel("预测类别")
    axis.set_ylabel("真实类别")
    axis.set_title(f"{name} 混淆矩阵（按真实类别归一化）")
    for true, row in enumerate(normalized):
        for pred, rate in enumerate(row):
            axis.text(pred, true, f"{rate:.0%}", ha="center", va="center",
                      color="white" if rate > 0.55 else "#172b4d", fontsize=8)
    figure.colorbar(heatmap, ax=axis, shrink=0.83)
    save_figure(figure, destination)


def plot_all(outputs, figures):
    histories = {}
    for name in CONFIGS:
        with (outputs / f"history_{name}.csv").open(encoding="utf-8", newline="") as stream:
            histories[name] = list(csv.DictReader(stream))
    for metric, label in (("loss", "损失"), ("accuracy", "准确率")):
        plot_history(histories, metric, f"自建 CNN · 训练与验证{label}",
                     figures / f"scratch_{metric}.png", scratch=True)
        plot_history(histories, metric, f"ResNet18 两档微调 · 验证{label}",
                     figures / f"resnet_val_{metric}.png", scratch=False)
    for name in CONFIGS:
        matrix = np.loadtxt(outputs / f"confusion_{name}.csv", delimiter=",", dtype=int)
        plot_confusion(matrix, name, figures / f"confusion_{name}.png")
        filename = f"wrong_examples_{name}.png"
        with atomic_path(figures / filename) as temporary:
            shutil.copyfile(outputs / filename, temporary)
    if all((outputs / f"confusion_{name}.csv").is_file() for name in SUPPLEMENT):
        plot_supplement(outputs, figures)
    if (outputs / "robustness.csv").is_file():
        plot_robustness(outputs / "robustness.csv", figures / "robustness.png")


def plot_supplement(outputs, figures):
    histories = {}
    for name in SUPPLEMENT:
        with (outputs / f"history_{name}.csv").open(encoding="utf-8", newline="") as stream:
            histories[name] = list(csv.DictReader(stream))
    for metric, label in (("loss", "损失"), ("accuracy", "准确率")):
        series = [(f"{name} {split}", histories[name], f"{prefix}_{metric}", f"C{index}")
                  for index, name in enumerate(SUPPLEMENT)
                  for split, prefix in (("训练", "train"), ("验证", "val"))]
        plot_series(series, metric, f"32×32 输入 ResNet18 · 训练与验证{label}",
                    figures / f"resnet32_{metric}.png")
    for name in SUPPLEMENT:
        matrix = np.loadtxt(outputs / f"confusion_{name}.csv", delimiter=",", dtype=int)
        plot_confusion(matrix, name, figures / f"confusion_{name}.png")


def plot_robustness(source, destination):
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    conditions = list(dict.fromkeys(row["condition"] for row in rows))
    names = list(dict.fromkeys(row["config"] for row in rows))
    accuracy = {(row["config"], row["condition"]): float(row["accuracy"]) * 100 for row in rows}
    labels = {"clean": "原图", "dark_0.75": "亮度 ×0.75", "dark_0.50": "亮度 ×0.50",
              "occ_8": "中心遮挡 8×8", "occ_12": "中心遮挡 12×12"}
    figure, axis = plt.subplots(figsize=(8.4, 4.3), layout="constrained")
    width = 0.8 / len(names)
    for offset, name in enumerate(names):
        positions = np.arange(len(conditions)) + (offset - (len(names) - 1) / 2) * width
        axis.bar(positions, [accuracy[name, condition] for condition in conditions],
                 width, label=name)
    axis.set_xticks(range(len(conditions)), [labels.get(c, c) for c in conditions])
    axis.set_ylabel("测试准确率（%）")
    axis.set_ylim(0, 100)
    axis.set_title("官方测试集上的亮度与遮挡扰动")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8, ncols=len(names), loc="upper center", bbox_to_anchor=(0.5, -0.08))
    save_figure(figure, destination)
