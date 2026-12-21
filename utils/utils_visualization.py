import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.utils_io import write_csv


def plot_classifier_history(history, output_dir):
    epoch_history = history["epochs"]
    validation_history = history["validation"]
    epoch_updates = [row["update"] for row in epoch_history]
    validation_updates = [row["update"] for row in validation_history]

    figure, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    axes[0].plot(epoch_updates, [row["loss"] for row in epoch_history], label="train")
    axes[0].plot(
        validation_updates,
        [row["cross_entropy"] for row in validation_history],
        label="val",
    )
    axes[0].plot(
        validation_updates,
        [row['selection_cross_entropy'] for row in validation_history],
        label='val selection CE',
    )
    axes[1].plot(epoch_updates, [row["accuracy"] for row in epoch_history], label="train crops")
    axes[1].plot(
        validation_updates,
        [row["accuracy"] for row in validation_history],
        label="val full images",
    )
    axes[1].plot(
        validation_updates, [row['quadrant_accuracy'] for row in validation_history], label='val quadrants'
    )
    axes[1].plot(
        validation_updates,
        [row['quadrant_all_correct_rate'] for row in validation_history],
        label='val all four correct',
    )
    c4_history = history.get('validation_c4', [])

    if c4_history:
        c4_updates = [row['update'] for row in c4_history]
        axes[0].plot(
            c4_updates, [row['selection_cross_entropy'] for row in c4_history], label='C4 selection CE'
        )
        axes[1].plot(c4_updates, [row['accuracy'] for row in c4_history], label='C4 full images')
        axes[1].plot(
            c4_updates, [row['quadrant_all_correct_rate'] for row in c4_history], label='C4 all four correct'
        )

    axes[2].plot(epoch_updates, [row["backbone_lr"] for row in epoch_history], label="backbone")
    axes[2].plot(epoch_updates, [row["head_lr"] for row in epoch_history], label="head")

    for axis, title in zip(axes, ("Cross-entropy", "Accuracy", "Learning rate")):
        axis.set(xlabel="Optimizer updates", title=title)
        axis.legend()

    axes[2].set_yscale("log")
    figure.tight_layout()
    figure.savefig(output_dir / "learning_curves.png", dpi=160)
    plt.close(figure)


def plot_deblur_history(history, path, final_training=False):
    figure, axes = plt.subplots(
        1, 1 if final_training else 2, figsize=(5 if final_training else 10, 4), squeeze=False
    )
    axes = axes[0]
    axes[0].plot([r['update'] for r in history['train']], [r['loss'] for r in history['train']])

    if history['train'] and 'reconstruction_loss' in history['train'][0]:
        axes[0].lines[0].set_label('Total loss')
        axes[0].plot(
            [r['update'] for r in history['train']],
            [r['reconstruction_loss'] for r in history['train']],
            label='Reconstruction objective',
        )
        axes[0].plot(
            [r['update'] for r in history['train']],
            [r['reblur_loss'] for r in history['train']],
            label='Reblur MSE (unweighted)',
        )
        axes[0].legend()

    axes[0].set(xlabel='Iteration', ylabel='Loss')
    if not final_training:
        axes[1].plot(
            [r['update'] for r in history['validation']],
            [float(r['psnr']) for r in history['validation']],
            label='Original',
        )
        if history.get('validation_c4'):
            axes[1].plot(
                [r['update'] for r in history['validation_c4']],
                [float(r['psnr']) for r in history['validation_c4']],
                label='C4',
            )
        axes[1].legend()
        axes[1].set(xlabel='Iteration', ylabel='Validation PSNR (dB)')

    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def format_confusion(confusion):
    """Render counts with pseudo targets in rows and predictions in columns."""
    labels = [str(index) for index in range(len(confusion))]
    lines = [
        "Confusion matrix (rows=pseudo target, columns=prediction; counts)",
        f"{'target/pred':>11} "
        + " ".join(f"{label:>5}" for label in labels)
        + f"  {'correct/total':>13}  {'class acc':>9}",
    ]

    for target, row in enumerate(confusion):
        total = sum(row)
        correct = row[target]
        accuracy = f"{correct / total:.1%}" if total else "N/A"
        lines.append(
            f"{target:>11} "
            + " ".join(f"{count:>5}" for count in row)
            + f"  {str(correct) + '/' + str(total):>13}  {accuracy:>9}"
        )
    return "\n".join(lines)


def plot_confusion(confusion, output_path):
    count = len(confusion)
    figure, axis = plt.subplots(figsize=(max(5, count * 0.5), max(4, count * 0.45)))
    axis.imshow(confusion, cmap="Blues", vmin=0)

    for target in range(count):
        for predicted_class in range(count):
            axis.text(
                predicted_class,
                target,
                str(confusion[target][predicted_class]),
                ha="center",
                va="center",
            )

    axis.set(
        xticks=range(count),
        yticks=range(count),
        xlabel="Predicted cluster ID",
        ylabel="Pseudo target cluster ID",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def quadrant_correct_count_rows(metrics):
    columns = metrics['quadrant_correct_count_order']
    rows = []
    for label, counts in enumerate(metrics['quadrant_correct_count_by_class']):
        rows.append(
            {
                'target_cluster_id': label,
                **{f'{number}_correct': count for number, count in zip(columns, counts)},
                'total_images': sum(counts),
            }
        )

    counts = metrics['quadrant_correct_count_histogram']
    rows.append(
        {
            'target_cluster_id': 'total',
            **{f'{number}_correct': count for number, count in zip(columns, counts)},
            'total_images': sum(counts),
        }
    )
    return rows


def format_quadrant_correct_counts(metrics):
    columns = metrics['quadrant_correct_count_order']
    lines = [
        'Correct quadrants per image (counts of images; each image has four quadrants)',
        f"{'target':>8} " + ' '.join(f'{number}/4'.rjust(6) for number in columns) + f" {'total':>6}",
    ]
    for row in quadrant_correct_count_rows(metrics):
        lines.append(
            f"{str(row['target_cluster_id']):>8} "
            + ' '.join(f"{row[f'{number}_correct']:>6}" for number in columns)
            + f" {row['total_images']:>6}"
        )
    return '\n'.join(lines)


def format_validation_tables(metrics):
    return '\n\n'.join(
        (
            f"[FULL IMAGE] {metrics['count']} images\n" + format_confusion(metrics['confusion_matrix']),
            f"[QUADRANTS] {metrics['quadrant_count']} regions\n"
            + format_confusion(metrics['quadrant_confusion_matrix']),
            format_quadrant_correct_counts(metrics),
        )
    )


def quadrant_correct_counts_figure(metrics):
    rows = quadrant_correct_count_rows(metrics)
    columns = metrics['quadrant_correct_count_order']
    figure, axis = plt.subplots(figsize=(7, max(3.5, 0.35 * len(rows))))
    axis.axis('off')
    table = axis.table(
        cellText=[[row[f'{number}_correct'] for number in columns] + [row['total_images']] for row in rows],
        rowLabels=[str(row['target_cluster_id']) for row in rows],
        colLabels=[f'{number}/4 correct' for number in columns] + ['Total images'],
        cellLoc='center',
        loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    axis.set_title('Correct quadrants per image (rows: target kernel; cells: image counts)')
    figure.tight_layout()
    return figure


def save_validation_figures(metrics, output_dir):
    plot_confusion(metrics['confusion_matrix'], output_dir / 'confusion_matrix.png')
    plot_confusion(metrics['quadrant_confusion_matrix'], output_dir / 'quadrant_confusion_matrix.png')
    write_csv(output_dir / 'quadrant_correct_counts.csv', quadrant_correct_count_rows(metrics))
    figure = quadrant_correct_counts_figure(metrics)
    figure.savefig(output_dir / 'quadrant_correct_counts.png', dpi=160)
    plt.close(figure)


def plot_refined_kernels(initial, refined, rows, output):
    import matplotlib.pyplot as plt
    import numpy as np

    ids = np.array([r['kernel_id'] for r in rows])
    top = max(float(initial.max()), float(refined.max()), 1e-12)
    residual_limit = max(float(np.abs(refined - initial).max()), 1e-12)

    for cluster in sorted(set(ids)):
        all_indices = np.flatnonzero(ids == cluster)
        for offset in range(0, len(all_indices), 20):
            indices = all_indices[offset : offset + 20]
            fig, axes = plt.subplots(len(indices), 3, figsize=(9, 2.4 * len(indices)), squeeze=False)
            for line, index in enumerate(indices):
                for col, (title, values) in enumerate(
                    (
                        ('Initial', initial[index]),
                        ('Refined', refined[index]),
                        ('Residual', refined[index] - initial[index]),
                    )
                ):
                    axes[line, col].imshow(
                        values,
                        cmap='coolwarm' if col == 2 else 'viridis',
                        vmin=-residual_limit if col == 2 else 0,
                        vmax=residual_limit if col == 2 else top,
                    )
                    axes[line, col].set_title(f'{rows[index]["image_id"]}: {title}', fontsize=8)
                    axes[line, col].axis('off')

            fig.tight_layout()
            fig.savefig(output / f'kernel_{cluster}_{offset // 20 + 1}.png', dpi=100)
            plt.close(fig)

    fig, axes = plt.subplots(len(set(ids)), 2, figsize=(6, 3 * len(set(ids))), squeeze=False)
    for line, cluster in enumerate(sorted(set(ids))):
        canonical = np.stack(
            [np.rot90(refined[i], -rows[i]['rotation_id']) for i in np.flatnonzero(ids == cluster)]
        )
        for col, (title, values) in enumerate((('Mean', canonical.mean(0)), ('Std', canonical.std(0)))):
            axes[line, col].imshow(values, cmap='viridis', vmin=0, vmax=top if col == 0 else None)
            axes[line, col].set_title(f'Kernel {cluster}: {title}')
            axes[line, col].axis('off')

    fig.tight_layout()
    fig.savefig(output / 'cluster_statistics.png', dpi=120)
    plt.close(fig)


def plot_restoration_comparison(rows, path, title='Original validation: 20 images, full-frame RGB PNG'):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, title in zip(axes, ('psnr', 'ssim'), ('PSNR (dB)', 'SSIM')):
        bars = axis.bar([row['method'] for row in rows], [row[metric] for row in rows])
        axis.bar_label(bars, fmt='%.4f', padding=3)
        axis.set(ylabel=title)
        axis.tick_params(axis='x', labelrotation=15)
        axis.margins(y=0.16)

    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_restoration_images(images, titles, path):
    figure, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 5))
    for axis, image, title in zip(axes, images, titles):
        axis.imshow(image)
        axis.set_title(title, fontsize=10)
        axis.axis('off')

    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(figure)


def classifier_disagreement_figure(prefix, images, probabilities, kernels, checkpoint_label):
    import numpy as np
    from matplotlib.colors import PowerNorm

    probabilities = np.asarray(probabilities, dtype=float)
    pooled = probabilities.mean(axis=0)
    predictions = probabilities.argmax(axis=1)
    selected = int(pooled.argmax())
    alternatives = sorted(set(predictions.tolist()) - {selected})
    candidates = [selected, *alternatives]
    colors = ['#167a60', '#d76b20', '#7756aa'][: len(candidates)]
    labels = [f'K{index // 4} / {(index % 4) * 90}°' for index in candidates]
    bar_labels = [*labels, f'Other {20 - len(candidates)} (sum)']
    bar_colors = [*colors, '#aab2bb']
    counts = sorted(np.unique(predictions, return_counts=True)[1], reverse=True)
    pattern = ':'.join(str(count) for count in counts)
    selected_votes = int((predictions == selected).sum())
    vote_label = 'majority' if selected_votes > 2 else 'plurality'
    figure = plt.figure(figsize=(20, 13.8), layout='constrained')
    grid = figure.add_gridspec(3, 4, height_ratios=[4.6, 1.8, 3.0])
    figure.suptitle(
        f'Prefix {prefix} | {checkpoint_label}\n'
        f'Votes {pattern} | Group selection: {labels[0]} | Mean softmax {pooled[selected]:.2%} '
        f'| {vote_label}: {selected_votes}/4',
        fontsize=19,
    )

    def probability_bars(axis, values, title):
        shown = np.r_[values[candidates], max(0.0, 1 - values[candidates].sum())] * 100
        bars = axis.barh(bar_labels, shown, color=bar_colors)
        axis.invert_yaxis()
        axis.set(xlim=(0, 119), title=title, xlabel='Softmax (%)')
        axis.set_xticks([0, 25, 50, 75, 100])
        axis.bar_label(bars, labels=[f'{value:.2f}%' for value in shown], padding=4, fontsize=11)
        axis.spines[['top', 'right']].set_visible(False)

    for index, (pixels, values, prediction) in enumerate(zip(images, probabilities, predictions)):
        axis = figure.add_subplot(grid[0, index])
        axis.imshow(pixels)
        axis.set_xticks([])
        axis.set_yticks([])
        matching = prediction == selected
        color = colors[0] if matching else colors[candidates.index(int(prediction))]
        axis.set_title(
            f'{prefix}_{index + 1}.png\n'
            f'Individual: K{prediction // 4} / {(prediction % 4) * 90}° = {values[prediction]:.2%}\n'
            f'P(group choice) = {values[selected]:.2%}',
            color=color,
            fontsize=13,
        )
        for spine in axis.spines.values():
            spine.set_color(color)
            spine.set_linewidth(3)
        probability_bars(figure.add_subplot(grid[1, index]), values, 'Individual probabilities')

    maximum = max(float(kernels[index].max()) for index in candidates)
    for index, (class_id, label, color) in enumerate(zip(candidates, labels, colors)):
        axis = figure.add_subplot(grid[2, index])
        axis.imshow(
            kernels[class_id],
            cmap='gray_r',
            norm=PowerNorm(gamma=0.5, vmin=0, vmax=maximum),
            interpolation='nearest',
        )
        role = 'GROUP SELECTED' if index == 0 else 'DISAGREEING PREDICTION'
        axis.set_title(f'{role}\n{label} | Group mean {pooled[class_id]:.2%}', color=color, fontsize=13)
        axis.set(xlabel='Kernel x', ylabel='Kernel y')
        axis.set_xticks([0, 10, 20, 30, 40])
        axis.set_yticks([0, 10, 20, 30, 40])

    probability_bars(
        figure.add_subplot(grid[2, len(candidates) :]), pooled, 'Mean of the four probability vectors'
    )
    figure.supxlabel(
        'Angles: counterclockwise kernel rotations. Kernel plots: shared square-root intensity scale. '
        'Disagreement does not establish an error without test labels.',
        fontsize=11,
    )
    return figure
