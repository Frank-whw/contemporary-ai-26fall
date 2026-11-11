"""Evaluate the locked checkpoint and persist auditable predictions."""

import numpy as np
import torch

from .artifacts import atomic_path, write_csv
from .data import CLASSES, make_loader
from .models import build_model
from .plot import wrong_examples
from .train import checkpoint_path

PREDICTION_FIELDS = ("index", "true", "pred", "prob")


def _predict(name, dataset, indices, outputs, device, *, batch_size, workers):
    model = build_model(name, pretrained=False)
    weights = torch.load(checkpoint_path(outputs, name), map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.to(device).eval()
    loader = make_loader(
        dataset, indices, name, batch_size, device, training=False, workers=workers
    )
    rows = []
    with torch.inference_mode():
        for images, labels, original_indices in loader:
            confidence, predicted = model(images.to(device)).softmax(dim=1).max(dim=1)
            rows.extend(zip(
                original_indices.tolist(), labels.tolist(), predicted.tolist(), confidence.tolist()
            ))
    return rows


def _read_predictions(path, indices):
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape != (len(indices), len(PREDICTION_FIELDS)):
        raise ValueError(f"Unexpected prediction count or columns in {path}")
    index, true, pred, prob = data.T
    if (
        not np.array_equal(index, indices)
        or not np.isin(true, np.arange(len(CLASSES))).all()
        or not np.isin(pred, np.arange(len(CLASSES))).all()
        or not ((prob >= 0) & (prob <= 1)).all()
    ):
        raise ValueError(f"Invalid prediction indices, classes, or probabilities in {path}")
    return index.astype(int), true.astype(int), pred.astype(int), prob


def evaluate_config(name, dataset, indices, outputs, device, *, batch_size, workers):
    path = outputs / f"test_preds_{name}.csv"
    if not path.exists():
        rows = _predict(name, dataset, indices, outputs, device,
                        batch_size=batch_size, workers=workers)
        write_csv(path, PREDICTION_FIELDS, rows)

    predictions = _read_predictions(path, indices)
    _, true, pred, _ = predictions
    count = len(CLASSES)
    matrix = np.bincount(count * true + pred, minlength=count * count).reshape(count, count)
    with atomic_path(outputs / f"confusion_{name}.csv") as temporary:
        np.savetxt(temporary, matrix, fmt="%d", delimiter=",")

    sheet = outputs / f"wrong_examples_{name}.png"
    if not sheet.exists():
        wrong_examples(dataset, predictions, matrix, name, sheet)

    totals = matrix.sum(axis=1)
    return {
        "samples": len(indices),
        "accuracy": float(np.mean(true == pred)),
        "per_class_recall": {
            label: float(matrix[i, i] / totals[i]) if totals[i] else None
            for i, label in enumerate(CLASSES)
        },
    }
