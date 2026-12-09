import argparse

import matplotlib
import torch

from datasets.classifier_dataset import read_rgb, to_input
from utils.utils_checkpoint import load_classifier_checkpoint
from utils.utils_io import resolve, run_output_dir, save_json, sha256, write_csv
from utils.utils_metric import classification_metrics
from utils.utils_runtime import configure_runtime

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def format_confusion(confusion):
    """Render counts with pseudo targets in rows and predictions in columns."""
    labels = [str(index) for index in range(len(confusion))]
    lines = [
        "Confusion matrix (rows=pseudo target, columns=prediction; counts)",
        f"{'target/pred':>11} " + " ".join(f"{label:>5}" for label in labels)
        + f"  {'correct/total':>13}  {'class acc':>9}",
    ]
    for target, row in enumerate(confusion):
        total = sum(row)
        correct = row[target]
        accuracy = f"{correct / total:.1%}" if total else "N/A"
        lines.append(
            f"{target:>11} " + " ".join(f"{count:>5}" for count in row)
            + f"  {str(correct) + '/' + str(total):>13}  {accuracy:>9}"
        )
    return "\n".join(lines)


def plot_confusion(confusion, output_path):
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.imshow(confusion, cmap="Blues", vmin=0)

    for target in range(5):
        for predicted_class in range(5):
            axis.text(
                predicted_class, target, str(confusion[target][predicted_class]),
                ha="center", va="center",
            )

    axis.set(
        xticks=range(5), yticks=range(5),
        xlabel="Predicted cluster ID", ylabel="Pseudo target cluster ID",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved kernel classifier.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    runtime = {"device": args.device, "seed": 42, "num_threads": 8}
    device = configure_runtime(runtime)
    weights_path = resolve(args.weights)
    model, checkpoint = load_classifier_checkpoint(weights_path, device)

    if args.output_dir:
        output_dir = resolve(args.output_dir)
    else:
        output_dir = run_output_dir(weights_path.parent, f"evaluation_{weights_path.stem}")

    validation_records = checkpoint["val_records"]
    if not validation_records:
        raise ValueError("Validation records are empty.")

    validation_logits = []
    validation_targets = []
    predictions = []

    model.eval()
    with torch.inference_mode():
        for record in validation_records:
            image_path = record["lq_path"]
            if sha256(image_path) != record["lq_sha256"]:
                raise ValueError(f"Validation input changed: {image_path}")

            inputs = to_input(read_rgb(image_path)).unsqueeze(0).to(device)
            logits = model(inputs)[0].float().cpu()
            if not torch.isfinite(logits).all():
                raise ValueError(f"Non-finite logits: {image_path}")

            target = record["cluster_id"]
            predicted_class = int(logits.argmax())
            probabilities = logits.softmax(0).tolist()

            validation_logits.append(logits)
            validation_targets.append(target)
            predictions.append({
                "image_id": record["image_id"],
                "target_cluster_id": target,
                "predicted_cluster_id": predicted_class,
                "correct": predicted_class == target,
                "confidence": max(probabilities),
                **{f"p_{index}": value for index, value in enumerate(probabilities)},
            })

    metrics = classification_metrics(
        torch.stack(validation_logits), validation_targets
    )
    metrics["label_basis"] = "HQ-derived pseudo cluster labels, not ground-truth kernels"
    metrics["input"] = "full RGB image, ImageNet normalization only"

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "metrics.json", metrics)
    write_csv(output_dir / "predictions.csv", predictions)
    save_json(output_dir / "checkpoint.json", {
        "weights": str(weights_path),
        "sha256": sha256(weights_path),
        "epoch": checkpoint["epoch"],
        "update": checkpoint["update"],
    })

    plot_confusion(metrics["confusion_matrix"], output_dir / "confusion_matrix.png")

    print(f'Validation accuracy: {metrics["accuracy"]:.2%} ({metrics["count"]} images)')
    print(f'Cross-entropy: {metrics["cross_entropy"]:.6f}')
    print(format_confusion(metrics["confusion_matrix"]))
    print(f"Saved: {output_dir}")


if __name__ == "__main__":
    main()
