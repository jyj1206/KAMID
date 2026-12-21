import argparse

import torch
from tqdm.auto import tqdm

from datasets.classifier_datasets import classifier_quadrants, read_rgb, to_input
from utils.utils_checkpoint import load_classifier_checkpoint
from utils.utils_classifier_predictions import (
    prediction_signature,
    save_prediction_metadata,
)
from utils.utils_dataset_records import build_c4_validation_records
from utils.utils_io import resolve, run_output_dir, save_json, sha256, write_csv
from utils.utils_metric import (
    CLASSIFIER_SELECTION_POLICY,
    classifier_validation_metrics,
)
from utils.utils_runtime import configure_runtime
from utils.utils_visualization import (
    format_validation_tables,
    save_validation_figures,
)


@torch.inference_mode()
def evaluate_classifier(
    model,
    records,
    device,
    description='Validation',
    *,
    show_progress=True,
    selection_policy=CLASSIFIER_SELECTION_POLICY,
):
    model.eval()
    full_logits, quadrant_logits, targets = [], [], []
    predictions, quadrant_rows = [], []
    positions = ('top_left', 'top_right', 'bottom_left', 'bottom_right')

    for record in tqdm(
        records, desc=description, unit='image', dynamic_ncols=True, leave=False, disable=not show_progress
    ):
        image = to_input(read_rgb(record['lq_path']))
        full = model(image.unsqueeze(0).to(device))[0].float().cpu()
        parts = torch.stack(
            [model(part.unsqueeze(0).to(device))[0].float().cpu() for part in classifier_quadrants(image)]
        )
        full_logits.append(full)
        quadrant_logits.append(parts)
        target = record['cluster_id']
        targets.append(target)
        probabilities = full.softmax(0).tolist()
        part_predictions = parts.argmax(-1)
        averaged = parts.softmax(-1).mean(0)
        predictions.append(
            {
                'image_id': record['image_id'],
                'target_cluster_id': target,
                'predicted_cluster_id': int(full.argmax()),
                'correct': int(full.argmax()) == target,
                'confidence': max(probabilities),
                **{f'p_{index}': value for index, value in enumerate(probabilities)},
                'quadrants_all_correct': bool((part_predictions == target).all()),
                'quadrants_correct_count': int((part_predictions == target).sum()),
                'quadrants_unanimous': bool((part_predictions == part_predictions[0]).all()),
                'quadrant_mean_probability_prediction': int(averaged.argmax()),
                **{
                    f'{position}_prediction': int(prediction)
                    for position, prediction in zip(positions, part_predictions)
                },
            }
        )

        for position, logits in zip(positions, parts):
            probabilities = logits.softmax(0).tolist()
            quadrant_rows.append(
                {
                    'image_id': record['image_id'],
                    'quadrant': position,
                    'target_cluster_id': target,
                    'predicted_cluster_id': int(logits.argmax()),
                    'correct': int(logits.argmax()) == target,
                    'confidence': max(probabilities),
                    **{f'p_{index}': value for index, value in enumerate(probabilities)},
                }
            )

    metrics = classifier_validation_metrics(
        torch.stack(full_logits),
        torch.stack(quadrant_logits),
        targets,
        selection_policy=selection_policy,
    )
    if full_logits[0].numel() == 20:
        logits = torch.stack(full_logits)
        family_log_probs = logits.log_softmax(-1).reshape(-1, 5, 4).logsumexp(-1)
        target_tensor = torch.tensor(targets)
        metrics['family_accuracy'] = float((family_log_probs.argmax(-1) == target_tensor // 4).float().mean())
        metrics['rotation_accuracy'] = float((logits.argmax(-1) % 4 == target_tensor % 4).float().mean())
        metrics['class_indexing'] = (
            'class_id = 4 * kernel_id + rotation_id; rotation_id 0..3 is CCW 0/90/180/270 degrees'
        )

    metrics['label_basis'] = 'HQ-derived pseudo cluster labels, not ground-truth kernels'
    metrics['input'] = (
        'Full RGB image and four nonoverlapping quadrants; no resizing; ImageNet normalization only'
    )
    metrics['quadrant_order'] = list(positions)
    return metrics, predictions, quadrant_rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved kernel classifier.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir")
    parser.add_argument('--validation-set', choices=('original', 'c4'), default='original')
    args = parser.parse_args()

    runtime = {"device": args.device, "seed": 42, "num_threads": 8}
    device = configure_runtime(runtime)
    weights_path = resolve(args.weights)
    model, checkpoint = load_classifier_checkpoint(weights_path, device)

    if args.output_dir:
        output_dir = resolve(args.output_dir)
    else:
        suffix = '_c4' if args.validation_set == 'c4' else ''
        output_dir = run_output_dir(weights_path.parent, f"evaluation_{weights_path.stem}{suffix}")

    validation_records = (
        checkpoint.get('c4_val_records', []) if args.validation_set == 'c4' else checkpoint['val_records']
    )
    if args.validation_set == 'c4' and checkpoint['config']['dataset'].get('c4_validation_dir'):
        validation_records, _ = build_c4_validation_records(checkpoint['config'])
    if not validation_records:
        raise ValueError("Validation records are empty.")

    for record in validation_records:
        if sha256(record['lq_path']) != record['lq_sha256']:
            raise ValueError(f"Validation input changed: {record['lq_path']}")
    metrics, predictions, quadrant_rows = evaluate_classifier(
        model,
        validation_records,
        device,
        selection_policy=checkpoint.get('selection_policy', CLASSIFIER_SELECTION_POLICY),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "metrics.json", metrics)
    write_csv(output_dir / "predictions.csv", predictions)
    write_csv(output_dir / "quadrant_predictions.csv", quadrant_rows)
    save_prediction_metadata(
        output_dir / "checkpoint.json",
        output_dir / "predictions.csv",
        prediction_signature(weights_path, [row['lq_path'] for row in validation_records]),
        {
            "weights": str(weights_path),
            "sha256": sha256(weights_path),
            "epoch": checkpoint["epoch"],
            "update": checkpoint["update"],
        },
    )

    save_validation_figures(metrics, output_dir)

    print(f'Validation accuracy: {metrics["accuracy"]:.2%} ({metrics["count"]} images)')
    print(f'Cross-entropy: {metrics["cross_entropy"]:.6f}')
    print(
        f'All four quadrants correct: {metrics["quadrant_all_correct_rate"]:.2%}; selection CE: {metrics["selection_cross_entropy"]:.6f}'
    )
    print(format_validation_tables(metrics))
    print(f"Saved: {output_dir}")


if __name__ == "__main__":
    main()
