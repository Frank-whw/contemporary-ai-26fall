"""Fixed stratified split and independent training/inference transforms."""

import random

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10

from .artifacts import atomic_path
from .models import NATIVE_32

SEED = 42
CLASSES = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "蛙", "马", "船", "卡车")
SCRATCH_MEAN = (0.5, 0.5, 0.5)
SCRATCH_STD = (0.5, 0.5, 0.5)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_run():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def cifar10(root, *, train):
    return CIFAR10(root=root, train=train, download=train)


def split_indices(targets, path):
    labels = np.asarray(targets)
    if not path.exists():
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=5000, random_state=SEED)
        train, val = next(splitter.split(np.zeros(len(labels)), labels))
        with atomic_path(path) as temporary, temporary.open("wb") as stream:
            np.savez_compressed(stream, train=train, val=val)

    with np.load(path, allow_pickle=False) as split:
        train, val = split["train"], split["val"]
    combined = np.concatenate((train, val))
    if (
        train.shape != (45000,)
        or val.shape != (5000,)
        or not np.issubdtype(combined.dtype, np.integer)
        or not np.array_equal(np.sort(combined), np.arange(len(labels)))
        or not np.all(np.bincount(labels[train], minlength=10) == 4500)
        or not np.all(np.bincount(labels[val], minlength=10) == 500)
    ):
        raise ValueError(f"Invalid CIFAR-10 split in {path}")
    return train, val


def image_transform(name, *, training, corruption=None):
    steps = [] if corruption is None else [corruption]
    if training:
        steps.extend([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()])
    if name == "scratch":
        mean, std = SCRATCH_MEAN, SCRATCH_STD
    else:
        if name not in NATIVE_32:
            steps.append(transforms.Resize(224))
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    steps.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(steps)


class IndexedImages(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = int(self.indices[position])
        image, label = self.dataset[index]
        return self.transform(image), label, index


def make_loader(dataset, indices, name, batch_size, device, *, training, workers,
                corruption=None):
    generator = torch.Generator().manual_seed(SEED)
    transform = image_transform(name, training=training, corruption=corruption)
    return DataLoader(
        IndexedImages(dataset, indices, transform),
        batch_size=batch_size,
        shuffle=training,
        generator=generator,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=device.type == "cuda",
    )
