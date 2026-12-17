"""Train the classifier. Run from the project root: python classifier/train.py"""

import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from dataset import PulseDataset, check_head_metrics, collate_fn, load_split
from model import PulseLSTM


LOGGED_SETTINGS = [
    "TRAIN_SHARD_DIR", "FEATURE_COLUMNS", "HEAD_METRICS", "BATCH_SIZE", "HIDDEN_SIZE", "NUM_LAYERS",
    "LEARNING_RATE", "DROPOUT", "ATTENTION_DROPOUT", "TARGET_REPLICATION_ALPHA",
    "NUM_EPOCHS", "MAX_SEQUENCE_LENGTH", "PATIENCE", "WEIGHT_DECAY",
    "LR_SCHEDULER", "LR_FACTOR", "LR_PATIENCE", "LR_MIN",
    "SEED", "GRAD_CLIP_NORM", "SAVE_EVERY_EPOCH", "RESUME_FROM",
]


def seed_epoch(seed, epoch, generator):
    """Seed every random source with seed + epoch.

    Reseeding at the start of every epoch means a run resumed from an epoch checkpoint
    sees the same shuffle order and dropout masks as the original run.
    """

    random.seed(seed + epoch)
    np.random.seed(seed + epoch)
    torch.manual_seed(seed + epoch)
    generator.manual_seed(seed + epoch)


def make_scheduler(optimizer):
    """Learning rate scheduler from the config, or None. Stepped once per epoch with the validation loss."""

    if config.LR_SCHEDULER == "none":
        return None

    # threshold=0 makes "better" mean a strictly lower loss, the same test early stopping uses.
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.LR_FACTOR, patience=config.LR_PATIENCE,
        threshold=0.0, min_lr=config.LR_MIN,
    )


def column_stats(array, names):
    """Mean and population std of each column of a 2D array, as lists of floats.

    Computed one column at a time in float64, so the temporary copy is one column, not the array.
    """

    mean, std = [], []

    for j, name in enumerate(names):

        column = array[:, j]
        m = float(column.mean(dtype=np.float64))
        s = float(column.std(dtype=np.float64))

        if not (np.isfinite(m) and np.isfinite(s) and s > 0):
            raise ValueError(f"Invalid statistics for {name}: mean={m}, std={s}.")

        mean.append(m)
        std.append(s)

    return mean, std


def step_loss(step_logits, labels, lengths):
    """Cross-entropy at every real time step, averaged per sample, then over the batch."""

    steps = step_logits.size(1)

    loss = F.cross_entropy(
        step_logits.transpose(1, 2), labels[:, None].expand(-1, steps), reduction="none"
    )

    lengths = lengths.to(loss.device)
    mask = torch.arange(loss.size(1), device=loss.device)[None, :] < lengths[:, None]

    return (loss.masked_fill(~mask, 0).sum(dim=1) / lengths).mean()


def run_epoch(model, loader, device, alpha, optimizer=None, desc=None):
    """Train when an optimizer is given, otherwise validate. Returns (loss, accuracy %).

    A progress bar (labelled desc) counts batches and shows the running loss and accuracy.
    It is cleared when the epoch ends.
    """

    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0

    with torch.set_grad_enabled(training), tqdm(loader, desc=desc, unit="batch", leave=False) as bar:

        for x, lengths, metrics, labels in bar:

            x = x.to(device, non_blocking=True)
            metrics = metrics.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training and alpha > 0:
                pooled_logits, step_logits = model(x, lengths, metrics, return_steps=True)
                loss = (
                    alpha * step_loss(step_logits, labels, lengths)
                    + (1 - alpha) * F.cross_entropy(pooled_logits, labels)
                )
            else:
                pooled_logits = model(x, lengths, metrics)
                loss = F.cross_entropy(pooled_logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()

                if config.GRAD_CLIP_NORM:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)

                optimizer.step()

            total_loss += loss.item() * len(labels)
            correct += (pooled_logits.argmax(dim=1) == labels).sum().item()
            count += len(labels)

            bar.set_postfix(
                loss=f"{total_loss / count:.4f}", acc=f"{100 * correct / count:.1f}%", refresh=False
            )

    return total_loss / count, 100 * correct / count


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

    check_head_metrics(config.HEAD_METRICS)
    head_metrics = list(config.HEAD_METRICS)

    # Seed before the model is built, and use deterministic cuDNN kernels.
    generator = None
    if config.SEED is not None:
        generator = torch.Generator()
        seed_epoch(config.SEED, 0, generator)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = torch.device("cuda")
    shard_dir = Path(config.TRAIN_SHARD_DIR)

    with open(shard_dir / "class_mapping.json", encoding="utf-8") as file:
        class_mapping = json.load(file)

    # Load both splits into RAM once.
    datasets = {}

    for split in ("train", "validation"):

        features, offsets, labels, metrics, _ = load_split(
            shard_dir, split, config.FEATURE_COLUMNS, config.MAX_SEQUENCE_LENGTH, head_metrics
        )

        if len(labels) == 0:
            raise RuntimeError(
                f"The '{split}' split in {shard_dir} has no samples. "
                "Training needs train and validation splits (build shards with VAL_RATIO > 0)."
            )

        datasets[split] = PulseDataset(features, offsets, labels, metrics)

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
    }

    # Normalization statistics come from the kept, truncated training samples only.
    # The model z-scores its raw inputs with them.
    model_args["feature_mean"], model_args["feature_std"] = column_stats(
        datasets["train"].features.numpy(), config.FEATURE_COLUMNS
    )

    if head_metrics:
        model_args["metric_mean"], model_args["metric_std"] = column_stats(
            datasets["train"].metrics.numpy(), head_metrics
        )

    model = PulseLSTM(**model_args).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = make_scheduler(optimizer)

    best_loss = float("inf")
    epochs_without_improvement = 0
    start_epoch = 1

    # Resume from an epoch checkpoint (model and optimizer state), always into a new run folder.
    if config.RESUME_FROM:
        state = torch.load(config.RESUME_FROM, map_location=device)
        if (
            state["model_args"] != model_args
            or state["class_mapping"] != class_mapping
            or state.get("head_metrics", []) != head_metrics
        ):
            raise ValueError(
                f"RESUME_FROM {config.RESUME_FROM} was trained with different model_args, "
                "class_mapping or head_metrics than the current config."
            )
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])  # includes the checkpoint's current learning rate
        # A checkpoint saved by a scheduled run continues its schedule: the reduced learning rate and
        # the plateau counters are kept, and factor, patience and minimum come from the current config.
        # Otherwise the learning rate is reset to LEARNING_RATE and the scheduler starts fresh.
        continue_schedule = scheduler is not None and state.get("scheduler_state") is not None
        for group in optimizer.param_groups:  # current config wins, so branches can change them
            if not continue_schedule:
                group["lr"] = config.LEARNING_RATE
            group["weight_decay"] = config.WEIGHT_DECAY
        if continue_schedule:
            scheduler.load_state_dict(state["scheduler_state"])
            scheduler.factor, scheduler.patience = config.LR_FACTOR, config.LR_PATIENCE
            scheduler.min_lrs = [config.LR_MIN] * len(optimizer.param_groups)
        start_epoch = state["epoch"] + 1
        best_loss = state["best_loss"]
        epochs_without_improvement = state["epochs_without_improvement"]

    run_dir = Path(config.CLASSIFIER_OUTPUT_DIR) / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True)
    log_path = run_dir / "training_log.txt"
    checkpoint_path = run_dir / "best_model.pt"
    epoch_dir = run_dir / "epochs"
    if config.SAVE_EVERY_EPOCH:
        epoch_dir.mkdir()

    def log(line):
        print(line)
        with open(log_path, "a", encoding="utf-8") as file:
            file.write(line + "\n")

    for name in LOGGED_SETTINGS:
        log(f"{name}: {getattr(config, name)}")

    log(f"classes: {n_classes}")
    log(f"train samples: {len(datasets['train']):,}")
    log(f"validation samples: {len(datasets['validation']):,}")

    for i, name in enumerate(config.FEATURE_COLUMNS):
        log(f"feature {name} mean {model_args['feature_mean'][i]:.4f}, std {model_args['feature_std'][i]:.4f} (training samples)")

    for i, name in enumerate(head_metrics):
        log(f"head metric {name} mean {model_args['metric_mean'][i]:.4f}, std {model_args['metric_std'][i]:.4f} (training samples)")

    if alpha > 0:
        log("note: train loss includes the target replication term; val loss is pooled only")

    if config.RESUME_FROM:
        log(f"resumed after epoch {start_epoch - 1}, best val loss so far {best_loss:.4f}, "
            f"patience {epochs_without_improvement}/{config.PATIENCE}")

    log("")

    for epoch in range(start_epoch, config.NUM_EPOCHS + 1):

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
                "model_state": model.state_dict(),
                "model_args": model_args,
                "feature_columns": list(config.FEATURE_COLUMNS),
                "head_metrics": head_metrics,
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

        # Per-epoch checkpoint with optimizer and scheduler state, usable as RESUME_FROM.
        if config.SAVE_EVERY_EPOCH:
            torch.save({
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                "model_args": model_args,
                "feature_columns": list(config.FEATURE_COLUMNS),
                "head_metrics": head_metrics,
                "max_sequence_length": config.MAX_SEQUENCE_LENGTH,
                "class_mapping": class_mapping,
                "epoch": epoch,
                "val_loss": val_loss,
                "best_loss": best_loss,
                "epochs_without_improvement": epochs_without_improvement,
            }, epoch_dir / f"epoch_{epoch:03d}.pt")

        if epochs_without_improvement >= config.PATIENCE:
            log(f"early stopping: no improvement for {config.PATIENCE} epochs")
            break

    log(f"best val loss {best_loss:.4f}, checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
