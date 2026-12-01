"""Train one fixed configuration and publish its best validation checkpoint."""

import math
from dataclasses import asdict, dataclass
from itertools import islice
from time import perf_counter

import torch
from torch import nn

from .artifacts import atomic_path, write_csv
from .data import make_loader, seed_run
from .models import build_model, set_training_mode

MOMENTUM = 0.9
MIN_DELTA = 0.001
QUICK_BATCHES = 2
HISTORY_FIELDS = ("epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
                  "head_lr", "backbone_lr", "seconds")


@dataclass(frozen=True)
class Config:
    lr: float
    weight_decay: float
    epochs: int
    patience: int
    backbone_lr: float | None = None
    batch_size: int = 128
    decay_conv: bool = False


CONFIGS = {
    "scratch": Config(0.1, 5e-4, 40, 8),
    "resnet_head": Config(1e-3, 1e-4, 15, 4),
    "resnet_full": Config(1e-3, 1e-4, 15, 4, backbone_lr=1e-4),
}
SUPPLEMENT = {
    "resnet32_pretrained": Config(0.1, 5e-4, 40, 8, decay_conv=True),
    "resnet32_scratch": Config(0.1, 5e-4, 40, 8, decay_conv=True),
    "resnet32_pretrained_lr0.01": Config(0.01, 5e-4, 40, 8, decay_conv=True),
}
ALL_CONFIGS = {**CONFIGS, **SUPPLEMENT}


class UnstableFirstEpoch(RuntimeError):
    pass


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def checkpoint_path(outputs, name):
    return outputs / "checkpoints" / f"{name}.pt"


def make_optimizer(model, config, lr):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        parameter_lr = lr
        if config.backbone_lr is not None and not name.startswith("fc."):
            parameter_lr = config.backbone_lr
        decayed = parameter.ndim == 2 or (config.decay_conv and parameter.ndim == 4)
        decay = config.weight_decay if decayed else 0.0
        groups.setdefault((parameter_lr, decay), []).append(parameter)
    return torch.optim.SGD(
        [{"params": parameters, "lr": rate, "weight_decay": decay}
         for (rate, decay), parameters in groups.items()],
        lr=lr,
        momentum=MOMENTUM,
    )


def run_epoch(model, loader, criterion, device, *, optimizer=None, limit=None):
    batches = loader if limit is None else islice(loader, limit)
    totals = torch.zeros(2, device=device)
    seen = 0
    with torch.set_grad_enabled(optimizer is not None):
        for inputs, labels, _ in batches:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            totals[0] += loss.detach() * len(labels)
            totals[1] += (logits.argmax(dim=1) == labels).sum()
            seen += len(labels)
    loss_sum, correct = totals.tolist()
    return loss_sum / seen, correct / seen


def _fit(name, dataset, train_indices, val_indices, outputs, device, *,
         config, lr, batch_size, quick, workers):
    seed_run()
    model = build_model(name, pretrained=True).to(device)
    optimizer = make_optimizer(model, config, lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader(
        dataset, train_indices, name, batch_size, device, training=True, workers=workers
    )
    val_loader = make_loader(
        dataset, val_indices, name, batch_size, device, training=False, workers=workers
    )
    limit = QUICK_BATCHES if quick else None
    best = None
    patience_best = -math.inf
    stale = 0
    history = []
    for epoch in range(1, (1 if quick else config.epochs) + 1):
        started = perf_counter()
        set_training_mode(model, name)
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, limit=limit
        )
        if (name == "scratch" or name in SUPPLEMENT) and epoch == 1 and (
                math.isnan(train_loss) or train_loss > 5):
            raise UnstableFirstEpoch(f"首轮训练损失 {train_loss:.4g}")
        model.eval()
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, limit=limit)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise ValueError(f"{name} 第 {epoch} 轮出现非有限损失")
        factor = scheduler.get_last_lr()[0] / scheduler.base_lrs[0]
        row = (epoch, train_loss, train_acc, val_loss, val_acc, lr * factor,
               None if config.backbone_lr is None else config.backbone_lr * factor,
               perf_counter() - started)
        history.append(row)
        if best is None or val_acc > best["val_accuracy"]:
            best = dict(zip(HISTORY_FIELDS, row))
            with atomic_path(checkpoint_path(outputs, name)) as temporary:
                torch.save(model.state_dict(), temporary)
        write_csv(outputs / f"history_{name}.csv", HISTORY_FIELDS, history)
        print(
            f"{name} {epoch:02d}/{1 if quick else config.epochs}  "
            f"train {train_loss:.4f} / {train_acc:.2%}  "
            f"val {val_loss:.4f} / {val_acc:.2%}  {row[-1]:.1f}s",
            flush=True,
        )
        scheduler.step()
        if val_acc >= patience_best + MIN_DELTA:
            patience_best, stale = val_acc, 0
        else:
            stale += 1
            if stale >= config.patience:
                break

    return {
        "best": best,
        "last": dict(zip(HISTORY_FIELDS, history[-1])),
        "epochs_completed": len(history),
        "stop": "early_stop" if stale >= config.patience else "budget",
    }


def is_memory_error(error):
    message = str(error).lower()
    return isinstance(error, torch.OutOfMemoryError) or "out of memory" in message


def train_config(name, dataset, train_indices, val_indices, outputs, device, *, quick, workers):
    config = ALL_CONFIGS[name]
    lr, batch_size = config.lr, config.batch_size
    retries = []
    started = perf_counter()
    while True:
        try:
            result = _fit(
                name, dataset, train_indices, val_indices, outputs, device,
                config=config, lr=lr, batch_size=batch_size, quick=quick, workers=workers,
            )
            break
        except UnstableFirstEpoch as error:
            if retries:
                raise
            retries.append(str(error))
            lr /= 10
        except RuntimeError as error:
            if name == "scratch" or retries or not is_memory_error(error):
                raise
            retries.append(f"{device.type} OOM，batch 128 改为 64")
            batch_size = 64

        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{name} 重跑：{retries[-1]}", flush=True)

    result.update({
        "config": {**asdict(config), "momentum": MOMENTUM, "min_delta": MIN_DELTA,
                   "lr_used": lr, "batch_size_used": batch_size, "workers": workers},
        "device": str(device),
        "seconds": perf_counter() - started,
        "retries": retries,
    })
    return result
