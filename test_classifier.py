import argparse
import re
from collections import Counter, defaultdict

import torch

from datasets.classifier_dataset import read_rgb, to_input
from utils.utils_checkpoint import load_classifier_checkpoint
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
        rows.append({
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
                row["individual_cluster_id"] == row["selected_cluster_id"]
                for row in predictions
            ),
        })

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
        "pair_agreement": sum(row["matching_pairs"] for row in rows) / sum(row["total_pairs"] for row in rows),
        "individual_class_counts": {index: individual_counts[index] for index in range(num_classes)},
        "selected_group_class_counts": {index: group_counts[index] for index in range(num_classes)},
        "disagreements": [row for row in rows if not row["all_agree"]],
        "note": "Consistency is not accuracy. Predicting one class for every image also gives perfect agreement; inspect class counts alongside agreement.",
    }
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description="Predict kernel classes for test images.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--input-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    runtime = {"device": args.device, "seed": 42, "num_threads": 8}
    device = configure_runtime(runtime)
    weights_path = resolve(args.weights)
    model, checkpoint = load_classifier_checkpoint(weights_path, device)

    input_dir = resolve(args.input_dir or checkpoint["config"]["dataset"]["test_dir"])
    if args.output_dir:
        output_dir = resolve(args.output_dir)
    else:
        output_dir = run_output_dir(weights_path.parent, f"test_{weights_path.stem}")

    image_groups = collect_test_groups(input_dir)

    image_predictions = []
    group_predictions = []
    selections = {}

    model.eval()
    with torch.inference_mode():
        for prefix, image_paths in sorted(image_groups.items()):
            image_probabilities = []

            for image_path in image_paths:
                inputs = to_input(read_rgb(image_path)).unsqueeze(0).to(device)
                logits = model(inputs)[0].float().cpu()
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Non-finite logits: {image_path}")

                image_probabilities.append(logits.softmax(0))

            mean_probabilities = torch.stack(image_probabilities).mean(0)
            selected_class = int(mean_probabilities.argmax())
            group_confidence = float(mean_probabilities[selected_class])

            group_predictions.append({
                "prefix": prefix,
                "count": len(image_paths),
                "selected_cluster_id": selected_class,
                "confidence": group_confidence,
                **{
                    f"p_{index}": value
                    for index, value in enumerate(mean_probabilities.tolist())
                },
            })

            for image_path, probabilities in zip(image_paths, image_probabilities):
                selections[image_path.name] = selected_class
                image_predictions.append({
                    "filename": image_path.name,
                    "prefix": prefix,
                    "individual_cluster_id": int(probabilities.argmax()),
                    "selected_cluster_id": selected_class,
                    "individual_confidence": float(probabilities.max()),
                    "group_confidence": group_confidence,
                    **{
                        f"p_{index}": value
                        for index, value in enumerate(probabilities.tolist())
                    },
                })

            print(
                f"{prefix}: cluster_id={selected_class}, "
                f"group confidence={group_confidence:.4f}",
                flush=True,
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "image_predictions.csv", image_predictions)
    write_csv(output_dir / "group_predictions.csv", group_predictions)
    consistency_rows, consistency = summarize_consistency(
        image_predictions, checkpoint["config"]["model"]["num_classes"]
    )
    write_csv(output_dir / "group_consistency.csv", consistency_rows)
    save_json(output_dir / "consistency.json", consistency)

    group_class_counts = Counter(
        prediction["selected_cluster_id"] for prediction in group_predictions
    )
    save_json(output_dir / "selected_kernels.json", {
        "class_indexing": "0-based; same order as assignments.csv and kernels.npy",
        "aggregation": "mean softmax probabilities across four images per prefix",
        "selections": selections,
        "groups": group_predictions,
        "group_class_counts": dict(group_class_counts),
        "note": "Predictions only. No test accuracy or enforced class proportions.",
    })
    save_json(output_dir / "checkpoint.json", {
        "weights": str(weights_path),
        "sha256": sha256(weights_path),
        "epoch": checkpoint["epoch"],
        "update": checkpoint["update"],
        "input_dir": str(input_dir),
        "images": len(image_predictions),
        "groups": len(group_predictions),
    })

    print(
        f"Individual prediction agreement: {consistency['unanimous_groups']}/"
        f"{consistency['groups']} groups ({consistency['unanimous_group_rate']:.2%}); "
        f"pair agreement={consistency['pair_agreement']:.2%}"
    )
    print(f"Group patterns: {consistency['pattern_counts']}")
    print(f"Individual class counts: {consistency['individual_class_counts']}")
    for row in consistency["disagreements"]:
        classes = [row[f"image_{index}_cluster_id"] for index in range(1, 5)]
        print(f"Disagreement {row['prefix']}: {classes}, pattern={row['pattern']}, selected={row['selected_cluster_id']}")
    print(
        f"Saved {len(image_predictions)} image predictions / "
        f"{len(group_predictions)} groups: {output_dir}"
    )


if __name__ == "__main__":
    main()
