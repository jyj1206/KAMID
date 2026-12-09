import argparse
import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from datasets.classifier_dataset import (
    EpochBatchSampler,
    ClassifierDataset,
    build_records,
    read_rgb,
    to_input,
)
from evaluation_classifier import format_confusion, plot_confusion
from models.classifier import KernelClassifier
from utils.utils_checkpoint import load_classifier_state, save_checkpoint
from utils.utils_config import read_classifier_config
from utils.utils_io import resolve, save_json, write_csv
from utils.utils_metric import classification_metrics
from utils.utils_runtime import configure_runtime, lr_factor, seed_all
from utils.utils_tensorboard import TrainingLogger

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_optimizer(model, training_config):
    grouped_parameters = {}
    for name, parameter in model.named_parameters():
        is_head = name.startswith("head.")
        use_weight_decay = parameter.ndim > 1
        grouped_parameters.setdefault((is_head, use_weight_decay), []).append(parameter)

    optimizer_groups = []
    for (is_head, use_weight_decay), parameters in grouped_parameters.items():
        learning_rate = (
            training_config["head_lr"] if is_head else training_config["backbone_lr"]
        )
        weight_decay = training_config["weight_decay"] if use_weight_decay else 0.0

        optimizer_groups.append({
            "params": parameters,
            "lr": learning_rate,
            "base_lr": learning_rate,
            "weight_decay": weight_decay,
        })

    return torch.optim.AdamW(optimizer_groups, betas=(0.9, 0.999))


def plot_history(history, output_dir):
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
    axes[1].plot(
        epoch_updates, [row["accuracy"] for row in epoch_history], label="train crops"
    )
    axes[1].plot(
        validation_updates,
        [row["accuracy"] for row in validation_history],
        label="val full images",
    )
    axes[2].plot(
        epoch_updates, [row["backbone_lr"] for row in epoch_history], label="backbone"
    )
    axes[2].plot(
        epoch_updates, [row["head_lr"] for row in epoch_history], label="head"
    )

    for axis, title in zip(axes, ("Cross-entropy", "Accuracy", "Learning rate")):
        axis.set(xlabel="Optimizer updates", title=title)
        axis.legend()

    axes[2].set_yscale("log")
    figure.tight_layout()
    figure.savefig(output_dir / "learning_curves.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Train a kernel classifier.")
    parser.add_argument("--config", default="config/classifier/original.yaml")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", help="auto, cpu, cuda, cuda:N")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", help="last.pt checkpoint from this experiment")
    parser.add_argument("--tensorboard-dir", default="tensorboard", help="Shared TensorBoard root; task and experiment subdirectories are added automatically.")
    parser.add_argument("--no-tensorboard", action="store_true")
    args = parser.parse_args()

    config = read_classifier_config(args.config)
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be positive.")
        config["training"]["epochs"] = args.epochs

    dataset_config = config["dataset"]
    model_config = config["model"]
    training_config = config["training"]
    runtime_config = config["runtime"]

    mode = training_config["mode"]
    device = configure_runtime(runtime_config, args.device)
    output_dir = resolve(
        args.output_dir or Path(config["experiment"]["output_dir"]) / mode
    )

    saved_checkpoint = None
    if args.resume:
        resume_path = resolve(args.resume)
        saved_checkpoint = torch.load(
            resume_path, map_location="cpu", weights_only=True
        )
        if (
            saved_checkpoint.get("format") != "kernel_classifier_v1"
            or not saved_checkpoint.get("epoch_complete")
        ):
            raise ValueError("Resume requires last.pt saved at an epoch boundary.")

        if saved_checkpoint["config"] != config or saved_checkpoint["mode"] != mode:
            raise ValueError("Resume config and mode must match the checkpoint.")

        if output_dir.resolve() != resume_path.parent.resolve():
            raise ValueError("Resume in the same output directory as last.pt.")

    elif output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. "
            "Use --resume or a new --output-dir."
        )

    train_records, validation_records, provenance = build_records(config, mode)
    if saved_checkpoint is not None:
        data_changed = (
            saved_checkpoint["provenance"] != provenance
            or saved_checkpoint["train_records"] != train_records
            or saved_checkpoint["val_records"] != validation_records
        )
        if data_changed:
            raise ValueError("Dataset or provenance changed since the checkpoint.")

    train_dataset = ClassifierDataset(
        train_records,
        size=dataset_config["crop_size"],
        border=dataset_config["crop_border"],
    )
    batch_sampler = EpochBatchSampler(
        train_records,
        batch_size=training_config["batch_size"],
        seed=runtime_config["seed"],
    )

    epochs = training_config["epochs"]
    updates_per_epoch = len(batch_sampler)
    total_updates = epochs * updates_per_epoch
    warmup_updates = training_config["warmup_updates"]

    if not 0 <= warmup_updates < total_updates:
        raise ValueError(
            f"warmup_updates={warmup_updates} must be less than "
            f"total_updates={total_updates}."
        )

    loader_generator = torch.Generator()
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=runtime_config["num_workers"],
        pin_memory=device.type == "cuda",
        generator=loader_generator,
    )

    seed_all(runtime_config["seed"])
    model = KernelClassifier(
        num_classes=model_config["num_classes"],
        pretrained=saved_checkpoint is None and model_config["pretrained"],
        weights_dir=resolve(model_config["weights_dir"]),
        freeze_bn_stats=model_config["freeze_bn_stats"],
    ).to(device)

    optimizer = build_optimizer(model, training_config)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 0
    update = 0
    best_metrics = {"accuracy": -1.0, "cross_entropy": float("inf")}
    history = {"epochs": [], "validation": []}

    if saved_checkpoint is not None:
        if saved_checkpoint["total_updates"] != total_updates:
            raise ValueError("Saved LR budget differs.")

        load_classifier_state(model, saved_checkpoint["model"])
        optimizer.load_state_dict(saved_checkpoint["optimizer"])
        start_epoch = saved_checkpoint["epoch"]
        update = saved_checkpoint["update"]
        best_metrics = saved_checkpoint["best"]
        history = saved_checkpoint["history"]
        if saved_checkpoint.get('sampling') != 'epoch_shuffle_without_replacement':
            print('Resume: switching to full-dataset shuffle from the next epoch; previous epochs keep their recorded sampling.', flush=True)

    use_amp = False
    if runtime_config["amp"] and device.type == "cuda":
        with torch.cuda.device(device):
            use_amp = torch.cuda.is_bf16_supported()

    dataset_summary = {
        "mode": mode,
        "train_count": len(train_records),
        "val_count": len(validation_records),
        "class_counts": dict(Counter(row["cluster_id"] for row in train_records)),
        "source_counts": dict(Counter(row["source"] for row in train_records)),
        "sampling": "epoch_shuffle_without_replacement",
        "drop_last": False,
        "epochs": epochs,
        "updates_per_epoch": updates_per_epoch,
        "total_updates": total_updates,
        "device": str(device),
        "precision": "bfloat16 autocast" if use_amp else "float32",
        "provenance": provenance,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "config.json", config)
    save_json(output_dir / "dataset_summary.json", dataset_summary)
    print(json.dumps(dataset_summary, indent=2), flush=True)
    logger = TrainingLogger(
        'classifier', output_dir, args.tensorboard_dir,
        resume_step=update if saved_checkpoint is not None else None,
        enabled=not args.no_tensorboard,
    )
    logger.replay_history(history)

    checkpoint = {
        "format": "kernel_classifier_v1",
        "config": config,
        "mode": mode,
        "sampling": "epoch_shuffle_without_replacement",
        "total_updates": total_updates,
        "provenance": provenance,
        "train_records": train_records,
        "val_records": validation_records,
        "class_indexing": "0-based, identical to assignments.csv and kernels.npy",
    }
    start_time = time.monotonic()

    for epoch in range(start_epoch, epochs):
        epoch_seed = runtime_config["seed"] + epoch
        seed_all(epoch_seed)
        loader_generator.manual_seed(epoch_seed)
        batch_sampler.epoch = epoch

        model.train()
        loss_sum = 0.0
        correct_count = 0
        sample_count = 0

        progress = tqdm(
            train_loader, desc=f"Train {epoch + 1}/{epochs}",
            unit="batch", dynamic_ncols=True,
        )
        for inputs, targets in progress:
            next_update = update + 1
            learning_rate_factor = lr_factor(
                next_update,
                total_updates,
                warmup_updates,
                training_config["warmup_start_ratio"],
                training_config["min_lr_ratio"],
            )

            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = parameter_group["base_lr"] * learning_rate_factor

            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
            ):
                logits = model(inputs)
                loss = criterion(logits, targets)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")

            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=float("inf"), error_if_nonfinite=True
            )
            optimizer.step()
            update = next_update

            loss_sum += loss.item() * len(targets)
            correct_count += int((logits.argmax(1) == targets).sum().item())
            sample_count += len(targets)
            progress.set_postfix(
                loss=f"{loss_sum / sample_count:.5f}",
                acc=f"{correct_count / sample_count:.3f}",
                update=f"{update}/{total_updates}", refresh=False,
            )

        validation_due = (
            (epoch + 1) % training_config["validate_every_epochs"] == 0
            or epoch + 1 == epochs
        )
        if validation_due:
            model.eval()
            validation_logits = []
            validation_targets = []

            with torch.inference_mode():
                for record in tqdm(
                    validation_records, desc="Validation", unit="image",
                    dynamic_ncols=True, leave=False,
                ):
                    image = to_input(read_rgb(record["lq_path"]))
                    prediction = model(image.unsqueeze(0).to(device))[0].float().cpu()
                    validation_logits.append(prediction)
                    validation_targets.append(record["cluster_id"])

            metrics = classification_metrics(
                torch.stack(validation_logits), validation_targets
            )
            metrics["label_basis"] = "HQ-derived pseudo cluster labels, not ground-truth kernels"
            metrics["input"] = "full RGB image, ImageNet normalization only"

            history["validation"].append({
                "epoch": epoch + 1,
                "update": update,
                "backbone_lr": training_config["backbone_lr"] * learning_rate_factor,
                "head_lr": training_config["head_lr"] * learning_rate_factor,
                **metrics,
            })

            validation_score = (metrics["accuracy"], -metrics["cross_entropy"])
            best_score = (best_metrics["accuracy"], -best_metrics["cross_entropy"])
            if validation_score > best_score:
                best_metrics = {
                    "accuracy": metrics["accuracy"],
                    "cross_entropy": metrics["cross_entropy"],
                    "update": update,
                }
                checkpoint.update({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "epoch_complete": False,
                    "update": update,
                    "best": best_metrics,
                    "history": history,
                })
                save_checkpoint(output_dir / "best.pt", checkpoint)

            tqdm.write(
                f"[VAL] epoch={epoch + 1}/{epochs} update={update}/{total_updates} "
                f'accuracy={metrics["accuracy"]:.4f} '
                f'CE={metrics["cross_entropy"]:.5f} '
                f'best={best_metrics["accuracy"]:.4f}',
            )
            tqdm.write(format_confusion(metrics["confusion_matrix"]))
            logger.classifier_validation(metrics, update)
            logger.scalars('best', {'accuracy': best_metrics['accuracy'], 'loss': best_metrics['cross_entropy']}, update)
            model.train()

        history["epochs"].append({
            "epoch": epoch + 1,
            "update": update,
            "loss": loss_sum / sample_count,
            "accuracy": correct_count / sample_count,
            "backbone_lr": training_config["backbone_lr"] * learning_rate_factor,
            "head_lr": training_config["head_lr"] * learning_rate_factor,
            "sampling": "epoch_shuffle_without_replacement",
        })
        checkpoint.update({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch + 1,
            "epoch_complete": True,
            "update": update,
            "best": best_metrics,
            "history": history,
        })

        save_json(output_dir / "history.json", history)
        save_checkpoint(output_dir / "last.pt", checkpoint)
        logger.scalars('train', {'loss': loss_sum / sample_count, 'accuracy': correct_count / sample_count}, update)
        logger.scalars('learning_rate', {
            'backbone_lr': training_config['backbone_lr'] * learning_rate_factor,
            'head_lr': training_config['head_lr'] * learning_rate_factor,
        }, update)
        logger.flush()
        tqdm.write(
            f"[TRAIN] epoch={epoch + 1}/{epochs} update={update} "
            f"loss={loss_sum / sample_count:.5f} "
            f"accuracy={correct_count / sample_count:.4f}",
        )

    best_checkpoint = torch.load(
        output_dir / "best.pt", map_location="cpu", weights_only=True
    )
    load_classifier_state(model, best_checkpoint["model"])
    model.eval()

    validation_logits = []
    validation_targets = []
    predictions = []

    with torch.inference_mode():
        for record in tqdm(
            validation_records, desc="Best checkpoint validation", unit="image",
            dynamic_ncols=True,
        ):
            inputs = to_input(read_rgb(record["lq_path"])).unsqueeze(0).to(device)
            logits = model(inputs)[0].float().cpu()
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

    metrics = classification_metrics(torch.stack(validation_logits), validation_targets)
    metrics["label_basis"] = "HQ-derived pseudo cluster labels, not ground-truth kernels"
    metrics["input"] = "full RGB image, ImageNet normalization only"

    tqdm.write(
        f'[BEST VAL] update={best_checkpoint["update"]} '
        f'accuracy={metrics["accuracy"]:.4f} CE={metrics["cross_entropy"]:.5f}'
    )
    tqdm.write(format_confusion(metrics["confusion_matrix"]))

    validation_dir = output_dir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    save_json(validation_dir / "metrics.json", metrics)
    write_csv(validation_dir / "predictions.csv", predictions)

    plot_confusion(metrics["confusion_matrix"], validation_dir / "confusion_matrix.png")

    plot_history(history, output_dir)

    save_json(output_dir / "summary.json", {
        **dataset_summary,
        "best": best_metrics,
        "run_elapsed_seconds": time.monotonic() - start_time,
    })
    print(f'Done. Best weights: {output_dir / "best.pt"}', flush=True)
    logger.close()


if __name__ == "__main__":
    main()
