import csv
from pathlib import Path

import numpy as np


def split_dataset(labels, train_ratio, seed):
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("Labels must be a nonempty 1D array.")
    if not 0 < train_ratio < 1:
        raise ValueError("Train ratio must be between 0 and 1.")

    clusters, counts = np.unique(labels, return_counts=True)
    val_total = len(labels) - round(len(labels) * train_ratio)

    if np.any(counts < 2):
        raise ValueError("Each cluster needs at least two images.")
    if val_total < len(clusters) or len(labels) - val_total < len(clusters):
        raise ValueError("The split cannot include every cluster in both sets.")

    expected = counts * val_total / len(labels)
    val_counts = np.clip(np.floor(expected).astype(int), 1, counts - 1)

    while val_counts.sum() < val_total:
        candidates = np.flatnonzero(val_counts < counts - 1)
        index = candidates[np.argmax((expected - val_counts)[candidates])]
        val_counts[index] += 1

    while val_counts.sum() > val_total:
        candidates = np.flatnonzero(val_counts > 1)
        index = candidates[np.argmax((val_counts - expected)[candidates])]
        val_counts[index] -= 1

    rng = np.random.default_rng(seed)
    train_indices = []
    val_indices = []

    for cluster, val_count in zip(clusters, val_counts):
        indices = rng.permutation(np.flatnonzero(labels == cluster))
        val_indices.extend(indices[:val_count].tolist())
        train_indices.extend(indices[val_count:].tolist())

    return sorted(train_indices), sorted(val_indices)


def save_assignments(dataset, labels, train_indices, val_indices, output_dir="results/kernel_estimation"):
    if len(labels) != len(dataset):
        raise ValueError("The number of labels must match the dataset size.")
    if sorted(list(train_indices) + list(val_indices)) != list(range(len(dataset))):
        raise ValueError("Train and validation indices must cover the dataset exactly once.")

    save_path = Path(output_dir) / "assignments.csv"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    train_set = set(train_indices)

    with save_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "hq_path", "lq_path", "cluster_id", "split"])

        for index, (hq_path, lq_path) in enumerate(dataset.image_paths):
            split = "train" if index in train_set else "val"
            writer.writerow([hq_path.stem, str(hq_path), str(lq_path), int(labels[index]), split])

    return save_path
