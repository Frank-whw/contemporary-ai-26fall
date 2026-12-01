"""Score locked checkpoints on darkened and centrally occluded test images."""

import csv

import numpy as np
import torch
from PIL import Image

from .artifacts import write_csv
from .data import make_loader
from .models import build_model
from .train import checkpoint_path

ROBUSTNESS_FIELDS = ("config", "condition", "samples", "accuracy")


class Corruption:
    def __init__(self, *, brightness=1.0, occlusion=0):
        self.brightness = brightness
        self.occlusion = occlusion

    def __call__(self, image):
        pixels = np.asarray(image, dtype=np.float32) * self.brightness
        if self.occlusion:
            start = (pixels.shape[0] - self.occlusion) // 2
            stop = start + self.occlusion
            pixels[start:stop, start:stop] = 0
        return Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype(np.uint8))


CONDITIONS = {
    "clean": None,
    "dark_0.75": Corruption(brightness=0.75),
    "dark_0.50": Corruption(brightness=0.5),
    "occ_8": Corruption(occlusion=8),
    "occ_12": Corruption(occlusion=12),
}


def read_robustness(path, samples):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        return {(row["config"], row["condition"]): float(row["accuracy"])
                for row in csv.DictReader(stream) if int(row["samples"]) == samples}


def evaluate_robustness(names, dataset, indices, outputs, device, *, batch_size, workers):
    done = read_robustness(outputs / "robustness.csv", len(indices))
    rows = []
    for name in names:
        if all((name, condition) in done for condition in CONDITIONS):
            rows.extend((name, condition, len(indices), done[name, condition])
                        for condition in CONDITIONS)
            continue
        model = build_model(name, pretrained=False)
        weights = torch.load(checkpoint_path(outputs, name), map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        model.to(device).eval()
        for condition, corruption in CONDITIONS.items():
            loader = make_loader(dataset, indices, name, batch_size, device, training=False,
                                 workers=workers, corruption=corruption)
            correct = 0
            with torch.inference_mode():
                for images, labels, _ in loader:
                    predicted = model(images.to(device)).argmax(dim=1).cpu()
                    correct += int((predicted == labels).sum())
            rows.append((name, condition, len(indices), correct / len(indices)))
            print(f"{name} {condition}  {rows[-1][-1]:.2%}", flush=True)
        write_csv(outputs / "robustness.csv", ROBUSTNESS_FIELDS, rows)
    return rows
