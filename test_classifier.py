import argparse
import re
from collections import Counter, defaultdict

import torch

from utils.utils_checkpoint import DEFAULT_STITCHED_CLASSIFIER
from utils.utils_classifier_predictions import (
    infer_image_probabilities,
    infer_stitched_probabilities,
    load_prediction_cache,
    prediction_lock,
    prediction_signature,
    save_prediction_metadata,
)
from utils.utils_io import resolve, run_output_dir, save_json, sha256, write_csv
from utils.utils_runtime import configure_runtime


def collect_test_groups(input_dir):
    image_groups = defaultdict(list)
    for image_path in sorted(input_dir.glob("*.png")):
        match = re.fullmatch(r"(.+)_([1-4])", image_path.stem)
        if match is None:
            raise ValueError(f"Expected prefix_1.png through prefix_4.png: {image_path.name}")

        prefix = match.group(1)
        image_groups[prefix].append(image_path)

    if not image_groups:
        raise ValueError(f"No test images found: {input_dir}")

    for prefix, image_paths in image_groups.items():
        suffixes = {path.stem.rsplit("_", 1)[1] for path in image_paths}
        if len(image_paths) != 4 or suffixes != {"1", "2", "3", "4"}:
            raise ValueError(f"Prefix {prefix} must contain four images numbered 1..4.")

    return image_groups


def summarize_consistency(image_predictions, num_classes):
    """Measure agreement before assigning the pooled prediction to each image."""
    groups = defaultdict(list)
    for prediction in image_predictions:
        groups[prediction["prefix"]].append(prediction)

    rows = []
    for prefix, predictions in sorted(groups.items()):
        predictions = sorted(predictions, key=lambda row: row["filename"])
        classes = [row["individual_cluster_id"] for row in predictions]
        counts = Counter(classes)
        pairs = len(classes) * (len(classes) - 1) // 2
        matching_pairs = sum(count * (count - 1) // 2 for count in counts.values())
        rows.append(
            {
                "prefix": prefix,
                **{
                    f"image_{index}_cluster_id": row["individual_cluster_id"]
                    for index, row in enumerate(predictions, 1)
                },
                "pattern": ":".join(map(str, sorted(counts.values(), reverse=True))),
                "all_agree": len(counts) == 1,
                "majority_count": max(counts.values()),
                "matching_pairs": matching_pairs,
                "total_pairs": pairs,
                "pair_agreement": matching_pairs / pairs,
                "selected_cluster_id": predictions[0]["selected_cluster_id"],
                "selected_agreement_count": sum(
                    row["individual_cluster_id"] == row["selected_cluster_id"] for row in predictions
                ),
            }
        )

    patterns = Counter(row["pattern"] for row in rows)
    individual_counts = Counter(row["individual_cluster_id"] for row in image_predictions)
    group_counts = Counter(row["selected_cluster_id"] for row in rows)
    unanimous = sum(row["all_agree"] for row in rows)
    summary = {
        "basis": "Individual argmax predictions before mean-softmax group selection",
        "groups": len(rows),
        "images": len(image_predictions),
        "unanimous_groups": unanimous,
        "unanimous_group_rate": unanimous / len(rows),
        "pattern_counts": {pattern: patterns[pattern] for pattern in ("4", "3:1", "2:2", "2:1:1", "1:1:1:1")},
        "pair_agreement": sum(row["matching_pairs"] for row in rows)
        / sum(row["total_pairs"] for row in rows),
        "individual_class_counts": {index: individual_counts[index] for index in range(num_classes)},
        "selected_group_class_counts": {index: group_counts[index] for index in range(num_classes)},
        "disagreements": [row for row in rows if not row["all_agree"]],
        "note": "Consistency is not accuracy. Predicting one class for every image also gives perfect agreement; inspect class counts alongside agreement.",
    }
    return rows, summary


def predict_test_kernels(
    weights_path,
    input_dir,
    device,
    output_dir=None,
    model=None,
    checkpoint=None,
    expected_weights_sha256=None,
    aggregation='stitched',
):
    if aggregation == 'stitched':
        return predict_stitched_test_kernels(
            weights_path, input_dir, device, output_dir, model, checkpoint, expected_weights_sha256
        )
    if aggregation != 'mean_softmax':
        raise ValueError(f'Unknown test aggregation: {aggregation}')
    weights_path = resolve(weights_path)
    input_dir = resolve(input_dir)
    output_dir = (
        resolve(output_dir)
        if output_dir
        else run_output_dir(weights_path.parent, f"test_{weights_path.stem}")
    )

    with prediction_lock(output_dir):
        image_groups = collect_test_groups(input_dir)
        paths = [path for _, group in sorted(image_groups.items()) for path in group]
        ids = [path.name for path in paths]
        signature = prediction_signature(weights_path, paths)
        if expected_weights_sha256 is not None and signature['weights_sha256'] != expected_weights_sha256:
            raise ValueError('Classifier weights changed after loading the model.')
        probabilities = load_prediction_cache(
            output_dir / 'image_predictions.csv', output_dir / 'checkpoint.json', signature, ids, 'filename'
        )
        cache_hit = probabilities is not None
        if not cache_hit:
            print('[Classifier cache MISS] Computing full-image test predictions.', flush=True)
            probabilities = infer_image_probabilities(weights_path, paths, device, model)
            if prediction_signature(weights_path, paths) != signature:
                raise RuntimeError('Classifier weights or test inputs changed during prediction.')

        by_filename = dict(zip(ids, probabilities))
        num_classes = probabilities.shape[1]

        image_predictions = []
        group_predictions = []
        selections = {}

        for prefix, image_paths in sorted(image_groups.items()):
            image_probabilities = [by_filename[path.name] for path in image_paths]

            mean_probabilities = torch.stack(image_probabilities).mean(0)
            selected_class = int(mean_probabilities.argmax())
            group_confidence = float(mean_probabilities[selected_class])

            group_predictions.append(
                {
                    "prefix": prefix,
                    "count": len(image_paths),
                    "selected_cluster_id": selected_class,
                    "confidence": group_confidence,
                    **{f"p_{index}": value for index, value in enumerate(mean_probabilities.tolist())},
                }
            )

            for image_path, probabilities in zip(image_paths, image_probabilities):
                selections[image_path.name] = selected_class
                image_predictions.append(
                    {
                        "filename": image_path.name,
                        "prefix": prefix,
                        "individual_cluster_id": int(probabilities.argmax()),
                        "selected_cluster_id": selected_class,
                        "individual_confidence": float(probabilities.max()),
                        "group_confidence": group_confidence,
                        **{f"p_{index}": value for index, value in enumerate(probabilities.tolist())},
                    }
                )

            selection_text = (
                f'kernel_id={selected_class // 4}, rotation_ccw={90 * (selected_class % 4)}'
                if num_classes == 20
                else f'cluster_id={selected_class}'
            )
            print(
                f"{prefix}: {selection_text}, group confidence={group_confidence:.4f}",
                flush=True,
            )

        if checkpoint is None:
            checkpoint = torch.load(weights_path, map_location='cpu', weights_only=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(output_dir / "image_predictions.csv", image_predictions)
        write_csv(output_dir / "group_predictions.csv", group_predictions)
        consistency_rows, consistency = summarize_consistency(image_predictions, num_classes)
        if num_classes == 20:
            consistency['class_indexing'] = (
                'class_id = 4 * kernel_id + rotation_id; CCW rotation_id * 90 degrees'
            )
        write_csv(output_dir / "group_consistency.csv", consistency_rows)
        save_json(output_dir / "consistency.json", consistency)

        group_class_counts = Counter(prediction["selected_cluster_id"] for prediction in group_predictions)
        save_json(
            output_dir / "selected_kernels.json",
            {
                "class_indexing": (
                    "class_id = 4 * kernel_id + rotation_id; CCW rotation_id * 90 degrees"
                    if num_classes == 20
                    else "0-based; same order as assignments.csv and kernels.npy"
                ),
                "aggregation": "mean softmax probabilities across four images per prefix",
                "selections": selections,
                "groups": group_predictions,
                "group_class_counts": dict(group_class_counts),
                "note": "Predictions only. No test accuracy or enforced class proportions.",
            },
        )
        save_prediction_metadata(
            output_dir / "checkpoint.json",
            output_dir / "image_predictions.csv",
            signature,
            {
                "weights": str(weights_path),
                "sha256": sha256(weights_path),
                "epoch": checkpoint["epoch"],
                "update": checkpoint["update"],
                "input_dir": str(input_dir),
                "images": len(image_predictions),
                "groups": len(group_predictions),
            },
        )

        print(
            f"Individual prediction agreement: {consistency['unanimous_groups']}/"
            f"{consistency['groups']} groups ({consistency['unanimous_group_rate']:.2%}); "
            f"pair agreement={consistency['pair_agreement']:.2%}"
        )
        print(f"Group patterns: {consistency['pattern_counts']}")
        print(f"Individual class counts: {consistency['individual_class_counts']}")
        for row in consistency["disagreements"]:
            classes = [row[f"image_{index}_cluster_id"] for index in range(1, 5)]
            print(
                f"Disagreement {row['prefix']}: {classes}, pattern={row['pattern']}, selected={row['selected_cluster_id']}"
            )
        print(
            f"Saved {len(image_predictions)} image predictions / "
            f"{len(group_predictions)} groups: {output_dir}"
        )
        return {
            'selections': selections,
            'groups': group_predictions,
            'image_predictions': image_predictions,
            'cache_hit': cache_hit,
            'output_dir': str(output_dir),
        }


def predict_stitched_test_kernels(
    weights_path,
    input_dir,
    device,
    output_dir=None,
    model=None,
    checkpoint=None,
    expected_weights_sha256=None,
):
    weights_path = resolve(weights_path)
    input_dir = resolve(input_dir)
    output_dir = (
        resolve(output_dir)
        if output_dir
        else run_output_dir(weights_path.parent, f'test_stitched_{weights_path.stem}')
    )

    with prediction_lock(output_dir):
        groups = collect_test_groups(input_dir)
        paths = [path for _, group in sorted(groups.items()) for path in group]
        ids = sorted(groups)
        signature = prediction_signature(weights_path, paths)
        signature['aggregation'] = 'stitched; layout [[1,2],[3,4]]; no resize or rotation'
        if expected_weights_sha256 is not None and signature['weights_sha256'] != expected_weights_sha256:
            raise ValueError('Classifier weights changed after loading the model.')
        probabilities = load_prediction_cache(
            output_dir / 'predictions.csv', output_dir / 'checkpoint.json', signature, ids, 'image_id'
        )
        cache_hit = probabilities is not None
        if not cache_hit:
            print('[Classifier cache MISS] Computing stitched test predictions.', flush=True)
            probabilities = infer_stitched_probabilities(weights_path, groups, device, model)
            current = prediction_signature(weights_path, paths)
            current['aggregation'] = signature['aggregation']
            if current != signature:
                raise RuntimeError('Classifier weights or test inputs changed during prediction.')

        predictions = []
        selections = {}
        for prefix, probability in zip(ids, probabilities):
            selected = int(probability.argmax())
            predictions.append(
                {
                    'image_id': prefix,
                    'predicted_cluster_id': selected,
                    **{f'p_{i}': value for i, value in enumerate(probability.tolist())},
                }
            )
            selections.update({path.name: selected for path in groups[prefix]})

        if not cache_hit:
            if checkpoint is None:
                checkpoint = torch.load(weights_path, map_location='cpu', weights_only=True)
            write_csv(output_dir / 'predictions.csv', predictions)
            save_prediction_metadata(
                output_dir / 'checkpoint.json',
                output_dir / 'predictions.csv',
                signature,
                {
                    'weights': str(weights_path),
                    'update': checkpoint['update'],
                    'input_dir': str(input_dir),
                    'images': len(paths),
                    'groups': len(ids),
                    'class_indexing': (
                        'class_id = 4 * kernel_id + rotation_id; CCW rotation_id * 90 degrees'
                        if probabilities.shape[1] == 20
                        else '0-based kernel_id'
                    ),
                    'selection': 'One stitched prediction per prefix, shared by its four original test images',
                },
            )

        print(
            f'Stitched classifier: {len(ids)} groups -> {len(selections)} test images; {output_dir}',
            flush=True,
        )
        return {
            'selections': selections,
            'groups': predictions,
            'image_predictions': [],
            'cache_hit': cache_hit,
            'output_dir': str(output_dir),
            'aggregation': 'stitched',
        }


def switch_resume_classifier(checkpoint, config):
    saved_config = checkpoint['config']
    saved_path = saved_config.get('kernel', {}).get('classifier_weights')
    requested_path = config.get('kernel', {}).get('classifier_weights')
    if not saved_path or not requested_path or resolve(saved_path) == resolve(requested_path):
        return
    previous, replacement = resolve(saved_path), resolve(requested_path)
    if (
        previous.name != 'best.pt'
        or replacement != previous.with_name('best_c4.pt')
        or checkpoint.get('validation_selection') != 'oracle'
    ):
        return

    input_dir = resolve(saved_config['dataset']['test_dir'])
    if input_dir != resolve(config['dataset']['test_dir']):
        raise ValueError('A classifier switch requires the original Test inputs.')
    groups = collect_test_groups(input_dir)
    ids = sorted(groups)
    paths = [path for group in ids for path in groups[group]]
    selections = []
    for weights in (previous, replacement):
        signature = prediction_signature(weights, paths)
        signature['aggregation'] = 'stitched; layout [[1,2],[3,4]]; no resize or rotation'
        if weights == previous and signature['weights_sha256'] != checkpoint['classifier']['sha256']:
            raise ValueError('The original classifier weights do not match the training checkpoint.')
        cache = run_output_dir(weights.parent, f'test_stitched_{weights.stem}')
        probabilities = load_prediction_cache(
            cache / 'predictions.csv', cache / 'checkpoint.json', signature, ids, 'image_id'
        )
        if probabilities is None or probabilities.shape[1] != 20:
            raise ValueError(f'Missing verified 20-class Test predictions for {weights}.')
        selections.append(probabilities.argmax(1))
    if not torch.equal(*selections):
        raise ValueError('The requested classifier selects different Test kernels.')

    saved_config['kernel'] = {**saved_config['kernel'], 'classifier_weights': requested_path}
    checkpoint['classifier'] = {'path': str(replacement), 'sha256': signature['weights_sha256']}
    print(f'Resume with {replacement.name}: verified identical stitched Test selections.', flush=True)


def main():
    parser = argparse.ArgumentParser(description="Predict kernel classes for test images.")
    parser.add_argument(
        "--weights",
        default=DEFAULT_STITCHED_CLASSIFIER,
        help="Classifier checkpoint (default: ResNet18 best_c4).",
    )
    parser.add_argument("--input-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--aggregation", choices=("stitched", "mean_softmax"), default="stitched")
    args = parser.parse_args()
    device = configure_runtime({"device": args.device, "seed": 42, "num_threads": 8})
    weights_path = resolve(args.weights)
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'kernel_classifier_v1':
        raise ValueError('Expected a classifier checkpoint.')
    input_dir = args.input_dir or checkpoint['config']['dataset']['test_dir']
    predict_test_kernels(
        weights_path, input_dir, device, args.output_dir, checkpoint=checkpoint, aggregation=args.aggregation
    )


if __name__ == "__main__":
    main()
