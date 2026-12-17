import json
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

import config


# Pulse metrics that config.HEAD_METRICS may name. tstart_us and tend_us are positions in the
# recording, not properties of the pulse, so they are not allowed.
HEAD_METRIC_CHOICES = ["fc_freq_hz", "knee_freq_hz", "duration_us", "fmax_hz", "fmin_hz", "quality"]


def read_manifest(shard_dir, split):
    """Return the manifest entries for one split, in file order."""

    with open(Path(shard_dir) / "manifest.jsonl", encoding="utf-8") as file:
        entries = [json.loads(line) for line in file if line.strip()]

    return [entry for entry in entries if entry["split"] == split]


def check_ram(needed_bytes):
    """Raise MemoryError if the data does not fit in RAM with the reserve left over."""

    gb = 1024 ** 3
    available = psutil.virtual_memory().available - config.RAM_RESERVE_GB * gb

    if needed_bytes > available:
        raise MemoryError(
            f"Dataset needs {needed_bytes / gb:.2f} GB, but only {available / gb:.2f} GB "
            f"is available after reserving {config.RAM_RESERVE_GB} GB."
        )


def check_head_metrics(metric_columns):
    """Raise ValueError if metric_columns has an unknown, disallowed or repeated name."""

    invalid = [c for c in metric_columns if c not in HEAD_METRIC_CHOICES]

    if invalid:
        raise ValueError(f"HEAD_METRICS {invalid} are not allowed. Choose from {HEAD_METRIC_CHOICES}.")

    if len(set(metric_columns)) != len(metric_columns):
        raise ValueError(f"HEAD_METRICS has repeated names: {list(metric_columns)}")


def shard_feature_indices(entry, feature_columns):
    """Column indexes of feature_columns in one manifest entry's features array.

    Only shards with raw features list their feature_columns. Older shards hold features
    normalized with normalization_stats.json and are rejected.
    """

    if "feature_columns" not in entry:
        raise ValueError(
            f"Shard {entry['files']['features']} has no feature_columns in the manifest, so it holds "
            "features normalized by the old pipeline. Rebuild the shards with build_shards.py."
        )

    stored = entry["feature_columns"]
    missing = [c for c in feature_columns if c not in stored]

    if missing:
        raise ValueError(f"Features {missing} are not in shard {entry['files']['features']}.")

    return [stored.index(c) for c in feature_columns]


def shard_metric_indices(entry, metric_columns):
    """Column indexes of metric_columns in one manifest entry's metrics array."""

    if not metric_columns:
        return []

    if "metrics" not in entry["files"]:
        raise ValueError(
            f"Shard {entry['files']['features']} has no metrics array. "
            "Rebuild the shards with build_shards.py to use HEAD_METRICS."
        )

    stored = entry["metric_columns"]
    missing = [c for c in metric_columns if c not in stored]

    if missing:
        raise ValueError(f"Metrics {missing} are not in shard {entry['files']['metrics']}.")

    return [stored.index(c) for c in metric_columns]


def load_split(shard_dir, split, feature_columns, max_len, metric_columns=()):
    """Load one split into RAM.

    Returns features (total_steps, n_features), offsets, labels, metrics (n_samples, n_metrics),
    and keep (indices of the kept samples in metadata order). Features and metrics are raw
    values. Samples with NaN in the features or the metrics are dropped.
    """

    shard_dir = Path(shard_dir)
    shards = []

    for entry in read_manifest(shard_dir, split):
        files = {key: shard_dir / path for key, path in entry["files"].items()}
        columns = shard_feature_indices(entry, feature_columns)
        labels = np.load(files["labels"])
        metric_indices = shard_metric_indices(entry, metric_columns)
        shard_metrics = (
            np.load(files["metrics"])[:, metric_indices] if metric_indices
            else np.empty((len(labels), 0), dtype=np.float32)
        )
        shards.append((
            np.load(files["features"], mmap_mode="r"),
            np.load(files["offsets"]),
            labels,
            shard_metrics,
            columns,
        ))

    total_steps = int(sum(np.minimum(np.diff(s[1]), max_len).sum() for s in shards))
    total_samples = sum(len(s[2]) for s in shards)
    check_ram((total_steps * len(feature_columns) + total_samples * len(metric_columns)) * 4)

    features = np.empty((total_steps, len(feature_columns)), dtype=np.float32)
    offsets, labels, metrics, keep = [0], [], [], []
    position = index = dropped = 0

    for shard_features, shard_offsets, shard_labels, shard_metrics, columns in shards:

        data = np.asarray(shard_features[:, columns])

        for i, label in enumerate(shard_labels):

            start = shard_offsets[i]
            sample = data[start:min(shard_offsets[i + 1], start + max_len)]

            if np.isnan(sample).any() or np.isnan(shard_metrics[i]).any():
                dropped += 1
            else:
                features[position:position + len(sample)] = sample
                position += len(sample)
                offsets.append(position)
                labels.append(label)
                metrics.append(shard_metrics[i])
                keep.append(index)

            index += 1

    print(f"{split}: loaded {len(labels):,} samples, dropped {dropped:,} with NaN values")

    return (
        features[:position],
        np.asarray(offsets, dtype=np.int64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(metrics, dtype=np.float32).reshape(len(labels), len(metric_columns)),
        np.asarray(keep, dtype=np.int64),
    )


class PulseDataset(Dataset):
    """Samples are views into one shared in-memory features array."""

    def __init__(self, features, offsets, labels, metrics):
        self.features = torch.from_numpy(features)
        self.offsets = offsets
        self.labels = torch.from_numpy(labels)
        self.metrics = torch.from_numpy(metrics)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        start, end = int(self.offsets[i]), int(self.offsets[i + 1])
        return self.features[start:end], self.metrics[i], self.labels[i]


def collate_fn(batch):
    """Zero-pad samples to the longest one in the batch."""

    samples, metrics, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in samples], dtype=torch.int64)

    return pad_sequence(samples, batch_first=True), lengths, torch.stack(metrics), torch.stack(labels)
