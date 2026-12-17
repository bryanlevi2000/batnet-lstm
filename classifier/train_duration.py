"""Train the classifier with the pulse duration added after attention pooling.
Run from the project root: python classifier/train_duration.py

Same as train.py, except for the model (model_duration.PulseLSTMDuration) and the
duration normalization: the mean and std of the training samples' durations are
computed at the start and saved in the checkpoint's model_args. Seeding (config.SEED)
and gradient clipping (config.GRAD_CLIP_NORM) work as in train.py. Per-epoch checkpoints
and resume are not part of this script.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from dataset import PulseDataset, collate_fn, load_split
from model_duration import PulseLSTMDuration
from train import make_scheduler, run_epoch, seed_epoch


LOGGED_SETTINGS = [
    "TRAIN_SHARD_DIR", "FEATURE_COLUMNS", "BATCH_SIZE", "HIDDEN_SIZE", "NUM_LAYERS",
    "LEARNING_RATE", "DROPOUT", "ATTENTION_DROPOUT", "TARGET_REPLICATION_ALPHA",
    "NUM_EPOCHS", "MAX_SEQUENCE_LENGTH", "PATIENCE", "WEIGHT_DECAY",
    "LR_SCHEDULER", "LR_FACTOR", "LR_PATIENCE", "LR_MIN",
    "PCHIP_TIME_INTERVAL", "SEED", "GRAD_CLIP_NORM",
]


def duration_stats(offsets):
    """Mean and population std of the sample durations (us), from the shard offsets."""

    durations = (np.diff(offsets) - 1) * config.PCHIP_TIME_INTERVAL
    mean, std = float(durations.mean()), float(durations.std())

    if not np.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid duration statistics: mean={mean}, std={std}.")

    return mean, std


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA, but no CUDA device is available.")

    alpha = config.TARGET_REPLICATION_ALPHA

    if not 0 <= alpha <= 1:
        raise ValueError(f"TARGET_REPLICATION_ALPHA must be between 0 and 1, got {alpha}.")

    if config.LR_SCHEDULER not in ("none", "plateau"):
        raise ValueError(f"LR_SCHEDULER must be 'none' or 'plateau', got {config.LR_SCHEDULER!r}.")

    if config.LR_SCHEDULER == "plateau" and not 0 < config.LR_FACTOR < 1:
        raise ValueError(f"LR_FACTOR must be between 0 and 1, got {config.LR_FACTOR}.")

    # Seeding and deterministic cuDNN, as in train.py. Reseeded at the start of every epoch.
    generator = None
    if config.SEED is not None:
        seed_epoch(config.SEED, 0, torch.Generator())
        generator = torch.Generator()
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = torch.device("cuda")
    shard_dir = Path(config.TRAIN_SHARD_DIR)

    with open(shard_dir / "class_mapping.json", encoding="utf-8") as file:
        class_mapping = json.load(file)

    # Load both splits into RAM once.
    datasets = {}

    for split in ("train", "validation"):

        features, offsets, labels, _ = load_split(
            shard_dir, split, config.FEATURE_COLUMNS, config.MAX_SEQUENCE_LENGTH
        )

        if len(labels) == 0:
            raise RuntimeError(
                f"The '{split}' split in {shard_dir} has no samples. "
                "Training needs train and validation splits (build shards with VAL_RATIO > 0)."
            )

        datasets[split] = PulseDataset(features, offsets, labels)

    # Duration statistics come from the training split only.
    duration_mean, duration_std = duration_stats(datasets["train"].offsets)

    loaders = {
        split: DataLoader(
            data,
            batch_size=config.BATCH_SIZE,
            shuffle=split == "train",
            collate_fn=collate_fn,
            num_workers=0,
            pin_memory=True,
            generator=generator if split == "train" else None,
        )
        for split, data in datasets.items()
    }

    n_classes = len(class_mapping)
    model_args = {
        "input_size": len(config.FEATURE_COLUMNS),
        "hidden_size": config.HIDDEN_SIZE,
        "num_layers": config.NUM_LAYERS,
        "n_classes": n_classes,
        "dropout": config.DROPOUT,
        "attention_dropout": config.ATTENTION_DROPOUT,
        "time_interval": config.PCHIP_TIME_INTERVAL,
        "duration_mean": duration_mean,
        "duration_std": duration_std,
    }
    model = PulseLSTMDuration(**model_args).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = make_scheduler(optimizer)

    best_loss = float("inf")
    epochs_without_improvement = 0

    run_dir = Path(config.CLASSIFIER_OUTPUT_DIR) / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True)
    log_path = run_dir / "training_log.txt"
    checkpoint_path = run_dir / "best_model.pt"

    def log(line):
        print(line)
        with open(log_path, "a", encoding="utf-8") as file:
            file.write(line + "\n")

    log("model: PulseLSTMDuration (pulse duration appended after attention pooling)")

    for name in LOGGED_SETTINGS:
        log(f"{name}: {getattr(config, name)}")

    log(f"classes: {n_classes}")
    log(f"train samples: {len(datasets['train']):,}")
    log(f"validation samples: {len(datasets['validation']):,}")
    log(f"duration mean {duration_mean:.1f} us, std {duration_std:.1f} us (training samples)")

    if alpha > 0:
        log("note: train loss includes the target replication term; val loss is pooled only")

    log("")

    for epoch in range(1, config.NUM_EPOCHS + 1):

        if config.SEED is not None:
            seed_epoch(config.SEED, epoch, generator)

        label = f"epoch {epoch}/{config.NUM_EPOCHS}"
        train_loss, train_acc = run_epoch(
            model, loaders["train"], device, alpha, optimizer, desc=f"{label} train"
        )
        val_loss, val_acc = run_epoch(
            model, loaders["validation"], device, alpha, desc=f"{label} validation"
        )

        log(
            f"epoch {epoch}/{config.NUM_EPOCHS} | "
            f"train loss {train_loss:.4f} acc {train_acc:.1f}% | "
            f"val loss {val_loss:.4f} acc {val_acc:.1f}%"
        )

        if val_loss < best_loss:

            best_loss = val_loss
            epochs_without_improvement = 0

            torch.save({
                "model_type": "duration",
                "model_state": model.state_dict(),
                "model_args": model_args,
                "feature_columns": list(config.FEATURE_COLUMNS),
                "max_sequence_length": config.MAX_SEQUENCE_LENGTH,
                "class_mapping": class_mapping,
                "epoch": epoch,
                "val_loss": val_loss,
            }, checkpoint_path)

            log(f"saved model (val loss {val_loss:.4f})")

        else:

            epochs_without_improvement += 1
            log(f"no improvement for {epochs_without_improvement}/{config.PATIENCE} epochs")

        if scheduler is not None:

            lr_before = optimizer.param_groups[0]["lr"]
            scheduler.step(val_loss)
            lr = optimizer.param_groups[0]["lr"]

            if lr != lr_before:
                log(f"learning rate reduced to {lr:.2e}")

        if epochs_without_improvement >= config.PATIENCE:
            log(f"early stopping: no improvement for {config.PATIENCE} epochs")
            break

    log(f"best val loss {best_loss:.4f}, checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
