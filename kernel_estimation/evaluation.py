import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import fftconvolve

from kernel_estimation.kernel_ops import apply_kernel


def reblur_mse(hq, lq, kernel, border, boundary="zero"):
    if hq.ndim != 3 or hq.shape[0] != 3 or hq.shape != lq.shape:
        raise ValueError("HQ and LQ must have the same shape (3, H, W).")
    if border < 0 or min(hq.shape[-2:]) <= 2 * border:
        raise ValueError("Evaluation border must leave a nonempty image interior.")

    hq = hq.detach().to(device="cpu", dtype=torch.float64)
    lq = lq.detach().to(device="cpu", dtype=torch.float64)
    kernel = kernel.detach().to(device="cpu", dtype=torch.float64)

    if boundary == "replicate":
        radius = kernel.shape[-1] // 2
        padded = np.pad(hq.numpy(), ((0, 0), (radius, radius), (radius, radius)), mode="edge")
        prediction = fftconvolve(padded, kernel.numpy()[None], mode="valid", axes=(-2, -1))
        error = torch.from_numpy(prediction).sub(lq).square()
    else:
        error = (apply_kernel(hq, kernel) - lq).square()

    mse = error.mean()
    mse_inner = error[:, border:-border, border:-border].mean() if border else mse
    if not torch.isfinite(mse) or not torch.isfinite(mse_inner):
        raise ValueError("Reblur MSE is not finite.")

    return mse.item(), mse_inner.item()


def evaluate_kernels(dataset, val_indices, labels, kernels, border, boundary="zero"):
    if len(labels) != len(dataset):
        raise ValueError("The number of labels must match the dataset size.")
    if kernels.ndim != 3 or kernels.shape[0] == 0:
        raise ValueError("Kernels must have shape (K, H, W) with K > 0.")
    if dataset.patch_size:
        raise ValueError("Evaluation requires full images without random cropping.")

    val_indices = list(val_indices)
    if not val_indices or len(set(val_indices)) != len(val_indices):
        raise ValueError("Validation indices must be nonempty and unique.")

    image_scores = []

    for index in val_indices:
        if index < 0 or index >= len(dataset):
            raise ValueError(f"Invalid dataset index: {index}")

        cluster = int(labels[index])
        if cluster < 0 or cluster >= len(kernels):
            raise ValueError(f"No kernel for cluster {cluster}.")

        hq, lq = dataset[index]
        mse, mse_inner = reblur_mse(hq, lq, kernels[cluster], border, boundary)
        image_id = dataset.image_paths[index][0].stem
        image_scores.append({"image_id": image_id, "cluster_id": cluster, "mse": mse, "mse_inner": mse_inner})

    cluster_scores = []

    for cluster in range(len(kernels)):
        scores = [row for row in image_scores if row["cluster_id"] == cluster]
        if not scores:
            raise ValueError(f"No validation images for cluster {cluster}.")
        cluster_scores.append(
            {
                "cluster_id": cluster,
                "count": len(scores),
                "mse": sum(row["mse"] for row in scores) / len(scores),
                "mse_inner": sum(row["mse_inner"] for row in scores) / len(scores),
            }
        )

    mean_mse = sum(row["mse"] for row in image_scores) / len(image_scores)
    mean_mse_inner = sum(row["mse_inner"] for row in image_scores) / len(image_scores)
    return image_scores, cluster_scores, mean_mse, mean_mse_inner


def evaluate_and_save(dataset, prepared, result, settings, output_dir, evaluation_border=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_scores, cluster_scores, mean_mse, mean_mse_inner = [], [], None, None
    if evaluation_border is None:
        evaluation_border = settings["size"] // 2

    if result["error"] is None:
        image_scores, cluster_scores, mean_mse, mean_mse_inner = evaluate_kernels(
            dataset,
            prepared["val_indices"],
            prepared["labels"],
            result["kernels"],
            evaluation_border,
            settings.get("boundary", "zero"),
        )
    else:
        (output_dir / "figures" / "kernels.png").unlink(missing_ok=True)

    for name in ("kernels", "raw_kernels"):
        path = output_dir / f"{name}.npy"
        if result["error"] is None:
            np.save(path, result[name].detach().cpu().numpy(), allow_pickle=False)
            print(f"Saved: {path}")
        else:
            path.unlink(missing_ok=True)

    scores = {
        "settings": settings,
        "image_ids": prepared["image_ids"],
        "labels": prepared["labels"],
        "train_indices": prepared["train_indices"],
        "val_indices": prepared["val_indices"],
        "mean_mse": mean_mse,
        "mean_mse_inner": mean_mse_inner,
        "evaluation_border": evaluation_border,
        "evaluation_boundary": settings.get("boundary", "zero"),
        "image_scores": image_scores,
        "cluster_scores": cluster_scores,
        "error": result["error"],
    }

    with (output_dir / "scores.json").open("w", encoding="utf-8") as file:
        json.dump(scores, file, indent=2, allow_nan=False)

    (output_dir / "kernels.pt").unlink(missing_ok=True)
    print(f"Saved: {output_dir}")
    if mean_mse is not None:
        print(f"Validation MSE (full): {mean_mse:.8f}")
        print(f"Validation MSE (inner, border={evaluation_border}): {mean_mse_inner:.8f}")

    return mean_mse, mean_mse_inner
