from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_kernels(
    kernels, mode="kernels", output_dir="results/kernel_estimation/figures", labels=None, scale="shared"
):
    """Plot actual values, or normalize each nonnegative kernel by its peak.

    Peak scaling changes display values only, preserving the input kernels.
    Shared scaling retains absolute magnitudes for quantitative comparisons.
    """
    if kernels.ndim != 3:
        raise ValueError("Kernels must have shape (N, H, W).")

    count = kernels.shape[0]
    if count == 0:
        raise ValueError("No kernels to plot.")

    if mode == "postprocess":
        if count != 2:
            raise ValueError("Postprocessing comparison requires two kernels.")
        if labels is not None:
            raise ValueError("Cluster labels are not used for postprocessing comparison.")

        titles = ["Before postprocessing", "After postprocessing"]
        groups = [(None, list(range(count)))]

    elif mode == "kernels":
        titles = [f"Kernel {index + 1}" for index in range(count)]

        if labels is None:
            groups = [(None, list(range(count)))]
        else:
            if len(labels) != count:
                raise ValueError("The number of labels must match the number of kernels.")

            labels = [int(label) for label in labels]
            groups = []

            for label in sorted(set(labels)):
                indices = [index for index in range(count) if labels[index] == label]
                groups.append((label, indices))

    else:
        raise ValueError(f"Unknown plot mode: {mode}")

    kernels = kernels.detach().cpu().numpy()
    if not np.isfinite(kernels).all():
        raise ValueError("Kernels must contain only finite values.")

    if scale == "peak":
        if (kernels < 0).any():
            raise ValueError(
                "Peak scaling requires nonnegative kernels; use shared scaling for signed kernels."
            )
        peaks = kernels.max(axis=(-2, -1), keepdims=True)
        kernels = kernels / np.where(peaks > 0, peaks, 1)
        vmin, vmax = 0, 1
        colorbar_label = "Relative intensity (each kernel / its maximum)"
    elif scale == "shared":
        vmin, vmax = kernels.min(), kernels.max()
        colorbar_label = "Kernel value (shared scale)"
    else:
        raise ValueError(f"Unknown kernel scale: {scale}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_paths = []

    for label, indices in groups:
        cols = min(5, len(indices))
        rows = (len(indices) + cols - 1) // cols
        fig, axes = plt.subplots(
            rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False, constrained_layout=True
        )
        axes = axes.ravel()

        for ax in axes:
            ax.set_axis_off()

        for position, index in enumerate(indices):
            panel = axes[position].imshow(
                kernels[index], cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest"
            )
            axes[position].set_title(titles[index])

        if label is None:
            filename = f"{mode}.png"
        else:
            fig.suptitle(f"Cluster {label} ({len(indices)} kernels)")
            filename = f"cluster_{label}.png"

        colorbar = fig.colorbar(panel, ax=axes[: len(indices)].tolist(), shrink=0.7)
        colorbar.set_label(colorbar_label)
        save_path = output_dir / filename

        try:
            fig.savefig(save_path, dpi=150)
        finally:
            plt.close(fig)

        save_paths.append(save_path)

    return save_paths
