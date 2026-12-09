from pathlib import Path
import csv
import json

import matplotlib.pyplot as plt
import numpy as np


def plot_kernels(kernels, mode="kernels", output_dir="results/kernel_estimation/figures", labels=None, scale="shared"):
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
            raise ValueError("Peak scaling requires nonnegative kernels; use shared scaling for signed kernels.")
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
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False, constrained_layout=True)
        axes = axes.ravel()

        for ax in axes:
            ax.set_axis_off()

        for position, index in enumerate(indices):
            panel = axes[position].imshow(kernels[index], cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
            axes[position].set_title(titles[index])

        if label is None:
            filename = f"{mode}.png"
        else:
            fig.suptitle(f"Cluster {label} ({len(indices)} kernels)")
            filename = f"cluster_{label}.png"

        colorbar = fig.colorbar(panel, ax=axes[:len(indices)].tolist(), shrink=0.7)
        colorbar.set_label(colorbar_label)
        save_path = output_dir / filename

        try:
            fig.savefig(save_path, dpi=150)
        finally:
            plt.close(fig)

        save_paths.append(save_path)

    return save_paths


def plot_method_comparison(rows, output_dir):
    selected = [row for row in rows if row["group"] == "methods"]
    if not selected:
        return None

    names = [row["name"] for row in selected]
    mse = [row["mse"] if row["mse"] is not None else float("nan") for row in selected]
    mse_inner = [row["mse_inner"] if row["mse_inner"] is not None else float("nan") for row in selected]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / "methods.png"

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - 0.2 for i in range(len(names))], mse, width=0.4, label="Full image")
    ax.bar([i + 0.2 for i in range(len(names))], mse_inner, width=0.4, label=f'Inner (border={selected[0]["evaluation_border"]})')
    ax.set_xticks(range(len(names)), names)
    ax.set_xlabel("Method")
    ax.set_ylabel("Validation MSE")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    try:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return save_path


def plot_elbow(rows, output_dir, sizes=None):
    selected = sorted([row for row in rows if row["group"] == "sizes"], key=lambda row: row["size"])
    if not selected:
        return None

    sizes = sorted(set(sizes if sizes is not None else [row['size'] for row in selected]))
    by_size = {row['size']: row for row in selected}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / "sizes.png"

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), constrained_layout=True)
    for ax, key, title, color in zip(
            axes, ['mse', 'mse_inner'],
            ['Full image', f'Inner (evaluation border={selected[0]["evaluation_border"]})'],
            ['#4b91ff', '#ff8653']):
        values = [by_size.get(size, {}).get(key) for size in sizes]
        values = [np.nan if value is None else value for value in values]
        ax.plot(sizes, values, marker='o', color=color, linewidth=1.8, markersize=4)
        ax.set_title(title)
        ax.set_xlabel('Kernel size')
        ax.set_ylabel('Mean validation reblur MSE')
        ax.set_xticks(sizes)
        ax.tick_params(axis='x', labelsize=9)
        ax.grid(alpha=0.25, linestyle=':')
    fig.suptitle('Kernel size ablation: mean MSE (lower is better)')

    try:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return save_path


def _image_psnr(mse):
    """PSNR of a [0, 1] RGB image, without silently clipping its MSE."""
    if not np.isfinite(mse) or mse < 0:
        raise ValueError('PSNR requires a finite nonnegative image MSE.')
    return float('inf') if mse == 0 else float(-10 * np.log10(mse))


def collect_size_scores(rows, ablation_dir):
    """Read completed active size results; do not alter scores/provenance files.

    Average image PSNRs, rather than converting the mean MSE to PSNR.
    Each kernel's mean uses only its assigned validation images; overall means
    weight images equally even if cluster counts differ.
    """
    records = []
    for row in sorted((r for r in rows if r['group'] == 'sizes'), key=lambda r: r['size']):
        if row['error'] is not None:
            continue
        path = Path(ablation_dir) / 'sizes' / row['name'] / 'scores.json'
        scores = json.loads(path.read_text())
        keys = ('method', 'size', 'border', 'solver', 'gamma')
        if (scores['error'] is not None
                or any(scores['settings'][key] != row[key] for key in keys)
                or scores['evaluation_border'] != row['evaluation_border']):
            raise ValueError(f'PSNR source does not match the active size result: {path}')
        images = scores['image_scores']
        if not images or len(images) != len(scores['val_indices']):
            raise ValueError(f'Incomplete validation image scores: {path}')
        clusters = sorted(set(scores['labels']))
        if set(image['cluster_id'] for image in images) != set(clusters):
            raise ValueError(f'Validation scores do not cover every kernel: {path}')
        for cluster in [None, *clusters]:
            group = images if cluster is None else [i for i in images if i['cluster_id'] == cluster]
            records.append({
                'size': row['size'], 'method': row['method'], 'gamma': row['gamma'],
                'estimation_border': row['border'], 'evaluation_border': row['evaluation_border'],
                'scope': 'overall' if cluster is None else 'kernel',
                'cluster_id': '' if cluster is None else cluster, 'count': len(group),
                'mse': float(np.mean([image['mse'] for image in group])),
                'mse_inner': float(np.mean([image['mse_inner'] for image in group])),
                'psnr': float(np.mean([_image_psnr(image['mse']) for image in group])),
                'psnr_inner': float(np.mean([_image_psnr(image['mse_inner']) for image in group])),
            })
    if len({r['evaluation_border'] for r in records}) > 1:
        raise ValueError('Size PSNR plots require a common evaluation border.')
    return records


def plot_size_scores(rows, output_dir, sizes=None):
    output_dir = Path(output_dir)
    records = collect_size_scores(rows, output_dir.parent)
    if not records:
        return []
    sizes = sorted(set(sizes if sizes is not None else [r['size'] for r in records]))
    output_dir.mkdir(parents=True, exist_ok=True)
    table = output_dir.parent / 'sizes_psnr.csv'
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    border = records[0]['evaluation_border']
    completed = len({r['size'] for r in records})
    colors = ['#4b91ff', '#61c77b', '#ff8653', '#ffd04a', '#b78aff']
    paths = []
    for per_kernel, metric, filename in [
            (False, 'psnr', 'sizes_psnr.png'),
            (True, 'psnr', 'sizes_psnr_by_kernel.png'),
            (True, 'mse', 'sizes_mse_by_kernel.png')]:
        fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True)
        groups = sorted({r['cluster_id'] for r in records if r['scope'] == 'kernel'}) if per_kernel else ['']
        for ax, key, title in zip(axes, [metric, f'{metric}_inner'],
                                  ['Full image', f'Inner (evaluation border={border})']):
            for index, cluster in enumerate(groups):
                values = {r['size']: r[key] for r in records if r['cluster_id'] == cluster}
                ax.plot(sizes, [values.get(size, np.nan) for size in sizes],
                        label=f'Kernel {cluster}' if per_kernel else 'All validation images',
                        marker='o', markersize=4, linewidth=1.8, color=colors[index % len(colors)])
            ax.set_title(title)
            ax.set_xlabel('Kernel size')
            ax.set_ylabel('Mean image reblur PSNR (dB)' if metric == 'psnr' else 'Mean validation reblur MSE')
            ax.set_xticks(sizes)
            ax.tick_params(axis='x', labelsize=9)
            ax.grid(alpha=0.25, linestyle=':')
            ax.spines[['top', 'right']].set_visible(False)
        title = 'Kernel-wise' if per_kernel else 'Overall'
        status = f' | {completed}/{len(sizes)} sizes evaluated' if completed < len(sizes) else ''
        metric_title = 'PSNR (higher is better)' if metric == 'psnr' else 'MSE (lower is better)'
        fig.suptitle(f'{title} validation reblur {metric_title}{status}')
        if per_kernel:
            fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center',
                       ncol=min(5, len(groups)), frameon=False)
        path = output_dir / filename
        try:
            fig.savefig(path, dpi=160, bbox_inches='tight')
        finally:
            plt.close(fig)
        paths.append(path)
    return [*paths, table]


def plot_gamma_sensitivity(rows, output_dir):
    selected = sorted([row for row in rows if row["group"] == "gammas"], key=lambda row: row["gamma"])
    if not selected:
        return None

    gammas = [row["gamma"] for row in selected]
    mse = [row["mse"] if row["mse"] is not None else float("nan") for row in selected]
    mse_inner = [row["mse_inner"] if row["mse_inner"] is not None else float("nan") for row in selected]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / "gammas.png"

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(gammas, mse, marker="o", label="Full image")
    ax.plot(gammas, mse_inner, marker="o", label=f'Inner (border={selected[0]["evaluation_border"]})')
    ax.set_xlabel("Gamma")
    ax.set_ylabel("Validation MSE")
    ax.legend()
    ax.grid(alpha=0.3)

    positive = [value for value in gammas if value > 0]
    if positive:
        ax.set_xscale("symlog", linthresh=min(positive))

    try:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    return save_path
