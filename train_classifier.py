import argparse
import json
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from datasets.classifier_datasets import ClassifierDataset, EpochBatchSampler
from evaluation_classifier import evaluate_classifier
from models.classifier import KernelClassifier
from models.classifier.modules.backbone import RESNET_BACKBONES
from utils.utils_checkpoint import load_classifier_state, save_checkpoint
from utils.utils_classifier_predictions import (
    prediction_signature,
    save_prediction_metadata,
)
from utils.utils_config import read_classifier_config
from utils.utils_dataset_records import build_c4_validation_records, build_records
from utils.utils_io import normalize_classifier_paths, resolve, save_json, write_csv
from utils.utils_metric import CLASSIFIER_SELECTION_POLICY, classifier_selection_score
from utils.utils_runtime import configure_runtime, lr_factor, seed_all
from utils.utils_tensorboard import TrainingLogger
from utils.utils_visualization import (
    format_validation_tables,
    save_validation_figures,
)
from utils.utils_visualization import plot_classifier_history as plot_history


def build_optimizer(model, training_config):
    grouped_parameters = {}
    for name, parameter in model.named_parameters():
        is_head = name.startswith("head.")
        use_weight_decay = parameter.ndim > 1
        grouped_parameters.setdefault((is_head, use_weight_decay), []).append(parameter)

    optimizer_groups = []
    for (is_head, use_weight_decay), parameters in grouped_parameters.items():
        learning_rate = training_config["head_lr"] if is_head else training_config["backbone_lr"]
        weight_decay = training_config["weight_decay"] if use_weight_decay else 0.0

        optimizer_groups.append(
            {
                "params": parameters,
                "lr": learning_rate,
                "base_lr": learning_rate,
                "weight_decay": weight_decay,
            }
        )

    return torch.optim.AdamW(optimizer_groups, betas=(0.9, 0.999))


def main():
    parser = argparse.ArgumentParser(description="Train a kernel classifier.")
    default_config = 'config/classifier/synthetic_resnet18.yaml'
    parser.add_argument("--config", help=f"Default: {default_config}; on resume, use the checkpoint config.")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", help="auto, cpu, cuda, cuda:N")
    parser.add_argument("--gpu-memory-mb", type=int, help="Optional CUDA allocator limit in MiB.")
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--backbone", choices=tuple(RESNET_BACKBONES), help="Override model.backbone; default resnet18."
    )
    parser.add_argument("--resume", help="last.pt checkpoint from this experiment")
    parser.add_argument(
        "--tensorboard-dir",
        default="tensorboard",
        help="Shared TensorBoard root; task and experiment subdirectories are added automatically.",
    )
    parser.add_argument("--no-tensorboard", action="store_true")
    args = parser.parse_args()

    saved_checkpoint = None
    resume_path = resolve(args.resume) if args.resume else None
    if resume_path is not None:
        if resume_path.name != 'last.pt':
            raise ValueError('Resume from last.pt, not best.pt.')
        saved_checkpoint = torch.load(resume_path, map_location='cpu', weights_only=True)
        if saved_checkpoint.get('format') != 'kernel_classifier_v1' or not saved_checkpoint.get(
            'epoch_complete'
        ):
            raise ValueError('Resume requires last.pt saved at an epoch boundary.')
        saved_checkpoint['config'] = normalize_classifier_paths(saved_checkpoint['config'])

    config = (
        read_classifier_config(args.config or default_config)
        if args.config is not None or saved_checkpoint is None
        else deepcopy(saved_checkpoint['config'])
    )
    if args.epochs is not None:
        if "iterations" in config["training"]:
            parser.error("--epochs cannot override an explicit training.iterations budget.")
        if args.epochs < 1:
            parser.error("--epochs must be positive.")
        config["training"]["epochs"] = args.epochs

    if args.backbone is not None:
        config["model"]["backbone"] = args.backbone

    dataset_config = config["dataset"]
    model_config = config["model"]
    training_config = config["training"]
    runtime_config = config["runtime"]
    checkpoint_policy = saved_checkpoint.get('selection_policy') if saved_checkpoint is not None else None
    selection_policy = training_config.get('selection_policy', CLASSIFIER_SELECTION_POLICY)
    if saved_checkpoint is not None and checkpoint_policy != selection_policy:
        raise ValueError('Resume requires the same full-image/four-quadrant best selection policy.')

    mode = training_config["mode"]
    device = configure_runtime(runtime_config, args.device)
    if args.gpu_memory_mb is not None:
        if device.type != 'cuda' or args.gpu_memory_mb <= 0:
            parser.error('--gpu-memory-mb requires CUDA and a positive limit.')
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        fraction = args.gpu_memory_mb * 1024**2 / total_bytes
        if fraction > 1:
            parser.error('--gpu-memory-mb exceeds device capacity.')
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    output_dir = resolve(
        args.output_dir
        or (
            resume_path.parent if resume_path is not None else Path(config["experiment"]["output_dir"]) / mode
        )
    )

    if saved_checkpoint is not None:
        if saved_checkpoint["config"] != config or saved_checkpoint["mode"] != mode:
            raise ValueError("Resume config and mode must match the checkpoint.")

        if output_dir.resolve() != resume_path.parent.resolve():
            raise ValueError("Resume in the same output directory as last.pt.")

    elif output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use --resume or a new --output-dir."
        )

    legacy_c4_mix = saved_checkpoint is not None and 'c4_training_mix' not in saved_checkpoint['provenance']
    train_records, validation_records, provenance = build_records(config, mode, legacy_c4_mix=legacy_c4_mix)
    c4_validation_records, c4_provenance = build_c4_validation_records(config)
    provenance.update(c4_provenance)

    if saved_checkpoint is not None:
        data_changed = (
            saved_checkpoint["provenance"] != provenance
            or saved_checkpoint["train_records"] != train_records
            or saved_checkpoint["val_records"] != validation_records
            or saved_checkpoint.get('c4_val_records', []) != c4_validation_records
        )
        if data_changed:
            raise ValueError("Dataset or provenance changed since the checkpoint.")

    train_dataset = ClassifierDataset(
        train_records,
        size=dataset_config["crop_size"],
        border=dataset_config["crop_border"],
        pad_small_images=dataset_config.get("pad_small_images", False),
    )
    batch_sampler = EpochBatchSampler(
        train_records,
        batch_size=training_config["batch_size"],
        seed=runtime_config["seed"],
    )

    updates_per_epoch = len(batch_sampler)
    total_updates = (
        training_config['iterations']
        if 'iterations' in training_config
        else training_config['epochs'] * updates_per_epoch
    )
    epochs = (total_updates + updates_per_epoch - 1) // updates_per_epoch
    validation_interval = training_config.get('validate_every_updates')
    warmup_updates = training_config["warmup_updates"]

    if not 0 <= warmup_updates < total_updates:
        raise ValueError(f"warmup_updates={warmup_updates} must be less than total_updates={total_updates}.")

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
        backbone=model_config.get("backbone", "resnet18"),
    ).to(device)

    optimizer = build_optimizer(model, training_config)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 0
    update = 0
    best_metrics = {
        "accuracy": -1.0,
        "cross_entropy": float("inf"),
        "quadrant_accuracy": -1.0,
        "quadrant_all_correct_rate": -1.0,
        "selection_cross_entropy": float("inf"),
    }
    history = {"epochs": [], "validation": []}
    best_c4_metrics = deepcopy(best_metrics)
    if c4_validation_records:
        history['validation_c4'] = []

    if saved_checkpoint is not None:
        if saved_checkpoint["total_updates"] != total_updates:
            raise ValueError("Saved LR budget differs.")

        load_classifier_state(model, saved_checkpoint["model"])
        optimizer.load_state_dict(saved_checkpoint["optimizer"])
        start_epoch = saved_checkpoint["epoch"]
        update = saved_checkpoint["update"]
        best_metrics = saved_checkpoint["best"]
        history = saved_checkpoint["history"]
        best_c4_metrics = saved_checkpoint.get('best_c4', best_c4_metrics)
        print(
            f'Resuming classifier: update={update}/{total_updates}, next epoch={start_epoch + 1}; {output_dir}',
            flush=True,
        )
        if saved_checkpoint.get('sampling') != 'epoch_shuffle_without_replacement':
            print(
                'Resume: switching to full-dataset shuffle from the next epoch; previous epochs keep their recorded sampling.',
                flush=True,
            )

    use_amp = False
    if runtime_config["amp"] and device.type == "cuda":
        with torch.cuda.device(device):
            use_amp = torch.cuda.is_bf16_supported()

    dataset_summary = {
        "mode": mode,
        "backbone": model_config.get("backbone", "resnet18"),
        "initialization": "ImageNet1K_V1" if model_config["pretrained"] else "scratch",
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "train_count": len(train_records),
        "val_count": len(validation_records),
        "c4_val_count": len(c4_validation_records),
        "class_counts": dict(Counter(row["cluster_id"] for row in train_records)),
        "source_counts": dict(Counter(row["source"] for row in train_records)),
        "sampling": "epoch_shuffle_without_replacement",
        "drop_last": False,
        "epochs": epochs,
        "updates_per_epoch": updates_per_epoch,
        "validate_every_updates": validation_interval
        or training_config["validate_every_epochs"] * updates_per_epoch,
        "pad_small_images": dataset_config.get("pad_small_images", False),
        "total_updates": total_updates,
        "selection_policy": selection_policy,
        "device": str(device),
        "precision": "bfloat16 autocast" if use_amp else "float32",
        "provenance": provenance,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "config.json", config)
    save_json(output_dir / "dataset_summary.json", dataset_summary)
    print(json.dumps(dataset_summary, indent=2), flush=True)
    logger = TrainingLogger(
        'classifier',
        output_dir,
        args.tensorboard_dir,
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
        "selection_policy": selection_policy,
        "provenance": provenance,
        "train_records": train_records,
        "val_records": validation_records,
        "c4_val_records": c4_validation_records,
        "class_indexing": (
            "4 * kernel_id + rotation_id; CCW rotation_id * 90 degrees"
            if model_config['num_classes'] == 20
            else "0-based, identical to assignments.csv and kernels.npy"
        ),
    }
    if saved_checkpoint is not None and 'selection_policy_transition' in saved_checkpoint:
        checkpoint['selection_policy_transition'] = saved_checkpoint['selection_policy_transition']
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
            train_loader,
            desc=f"Train {epoch + 1}/{epochs}",
            unit="batch",
            dynamic_ncols=True,
            total=min(updates_per_epoch, total_updates - update),
        )
        for batch_index, (inputs, targets) in enumerate(progress, 1):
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

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, targets)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=float("inf"), error_if_nonfinite=True)
            optimizer.step()
            update = next_update

            loss_sum += loss.item() * len(targets)
            correct_count += int((logits.argmax(1) == targets).sum().item())
            sample_count += len(targets)
            progress.set_postfix(
                loss=f"{loss_sum / sample_count:.5f}",
                acc=f"{correct_count / sample_count:.3f}",
                update=f"{update}/{total_updates}",
                refresh=False,
            )

            epoch_ending = batch_index == updates_per_epoch or update == total_updates
            validation_due = (
                (update % validation_interval == 0 or update == total_updates)
                if validation_interval is not None
                else epoch_ending
                and ((epoch + 1) % training_config['validate_every_epochs'] == 0 or update == total_updates)
            )
            if validation_due:
                metrics, _, _ = evaluate_classifier(
                    model, validation_records, device, selection_policy=selection_policy
                )

                history["validation"].append(
                    {
                        "epoch": epoch + 1,
                        "update": update,
                        "backbone_lr": training_config["backbone_lr"] * learning_rate_factor,
                        "head_lr": training_config["head_lr"] * learning_rate_factor,
                        **metrics,
                    }
                )

                validation_score = classifier_selection_score(metrics, selection_policy)
                best_score = classifier_selection_score(best_metrics, selection_policy)
                if validation_score > best_score:
                    best_metrics = {
                        "accuracy": metrics["accuracy"],
                        "cross_entropy": metrics["cross_entropy"],
                        "quadrant_all_correct_rate": metrics["quadrant_all_correct_rate"],
                        "quadrant_accuracy": metrics["quadrant_accuracy"],
                        "quadrant_cross_entropy": metrics["quadrant_cross_entropy"],
                        "quadrant_unanimous_rate": metrics["quadrant_unanimous_rate"],
                        "selection_cross_entropy": metrics["selection_cross_entropy"],
                        "update": update,
                    }
                    checkpoint.update(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "epoch": epoch + 1,
                            "epoch_complete": False,
                            "update": update,
                            "best": best_metrics,
                            "history": history,
                        }
                    )
                    save_checkpoint(output_dir / "best.pt", checkpoint)

                tqdm.write(
                    f"[VAL] epoch={epoch + 1}/{epochs} update={update}/{total_updates} "
                    f'accuracy={metrics["accuracy"]:.4f} '
                    f'CE={metrics["cross_entropy"]:.5f} '
                    f'quadrant_accuracy={metrics["quadrant_accuracy"]:.4f} '
                    f'four_correct={metrics["quadrant_all_correct_rate"]:.4f} '
                    f'selection_CE={metrics["selection_cross_entropy"]:.5f} '
                    f'best={best_metrics["accuracy"]:.4f}',
                )
                tqdm.write(format_validation_tables(metrics))
                logger.classifier_validation(metrics, update)
                logger.scalars(
                    'best',
                    {
                        'accuracy': best_metrics['accuracy'],
                        'loss': best_metrics['cross_entropy'],
                        'quadrant_accuracy': best_metrics['quadrant_accuracy'],
                        'quadrant_all_correct_rate': best_metrics['quadrant_all_correct_rate'],
                        'selection_cross_entropy': best_metrics['selection_cross_entropy'],
                    },
                    update,
                )

                if c4_validation_records:
                    c4_metrics, _, _ = evaluate_classifier(
                        model,
                        c4_validation_records,
                        device,
                        description='C4 validation',
                        show_progress=False,
                        selection_policy=selection_policy,
                    )
                    history['validation_c4'].append({'epoch': epoch + 1, 'update': update, **c4_metrics})
                    if classifier_selection_score(c4_metrics, selection_policy) > classifier_selection_score(
                        best_c4_metrics, selection_policy
                    ):
                        best_c4_metrics = {**c4_metrics, 'update': update}
                        checkpoint.update(
                            model=model.state_dict(),
                            optimizer=optimizer.state_dict(),
                            epoch=epoch + 1,
                            epoch_complete=False,
                            update=update,
                            best=best_metrics,
                            best_c4=best_c4_metrics,
                            history=history,
                        )
                        save_checkpoint(output_dir / 'best_c4.pt', checkpoint)

                    logger.scalars(
                        'val_c4',
                        {
                            key: c4_metrics[key]
                            for key in (
                                'accuracy',
                                'cross_entropy',
                                'quadrant_accuracy',
                                'quadrant_all_correct_rate',
                                'selection_cross_entropy',
                            )
                        },
                        update,
                    )
                    logger.scalars(
                        'best_c4',
                        {
                            key: best_c4_metrics[key]
                            for key in (
                                'accuracy',
                                'cross_entropy',
                                'quadrant_accuracy',
                                'quadrant_all_correct_rate',
                                'selection_cross_entropy',
                            )
                        },
                        update,
                    )

                model.train()

            if update == total_updates:
                break

        history["epochs"].append(
            {
                "epoch": epoch + 1,
                "update": update,
                "loss": loss_sum / sample_count,
                "accuracy": correct_count / sample_count,
                "backbone_lr": training_config["backbone_lr"] * learning_rate_factor,
                "head_lr": training_config["head_lr"] * learning_rate_factor,
                "sampling": "epoch_shuffle_without_replacement",
            }
        )
        checkpoint.update(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "epoch_complete": True,
                "update": update,
                "best": best_metrics,
                "history": history,
                "best_c4": best_c4_metrics,
            }
        )

        save_json(output_dir / "history.json", history)
        save_checkpoint(output_dir / "last.pt", checkpoint)
        logger.scalars(
            'train', {'loss': loss_sum / sample_count, 'accuracy': correct_count / sample_count}, update
        )
        logger.scalars(
            'learning_rate',
            {
                'backbone_lr': training_config['backbone_lr'] * learning_rate_factor,
                'head_lr': training_config['head_lr'] * learning_rate_factor,
            },
            update,
        )
        logger.flush()
        tqdm.write(
            f"[TRAIN] epoch={epoch + 1}/{epochs} update={update} "
            f"loss={loss_sum / sample_count:.5f} "
            f"accuracy={correct_count / sample_count:.4f}",
        )

    best_checkpoint = torch.load(output_dir / "best.pt", map_location="cpu", weights_only=True)
    load_classifier_state(model, best_checkpoint["model"])
    model.eval()

    metrics, predictions, quadrant_rows = evaluate_classifier(
        model,
        validation_records,
        device,
        description='Best checkpoint validation',
        selection_policy=selection_policy,
    )

    tqdm.write(
        f'[BEST VAL] update={best_checkpoint["update"]} '
        f'accuracy={metrics["accuracy"]:.4f} CE={metrics["cross_entropy"]:.5f} '
        f'four_correct={metrics["quadrant_all_correct_rate"]:.4f} '
        f'selection_CE={metrics["selection_cross_entropy"]:.5f}'
    )
    tqdm.write(format_validation_tables(metrics))

    validation_dir = output_dir / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    save_json(validation_dir / "metrics.json", metrics)
    write_csv(validation_dir / "predictions.csv", predictions)
    save_prediction_metadata(
        validation_dir / 'checkpoint.json',
        validation_dir / 'predictions.csv',
        prediction_signature(output_dir / 'best.pt', [row['lq_path'] for row in validation_records]),
        {
            'weights': str(output_dir / 'best.pt'),
            'epoch': best_checkpoint['epoch'],
            'update': best_checkpoint['update'],
        },
    )
    write_csv(validation_dir / "quadrant_predictions.csv", quadrant_rows)

    save_validation_figures(metrics, validation_dir)

    if c4_validation_records:
        c4_path = output_dir / 'best_c4.pt'
        c4_checkpoint = torch.load(c4_path, map_location='cpu', weights_only=True)
        load_classifier_state(model, c4_checkpoint['model'])
        c4_metrics, c4_predictions, c4_quadrants = evaluate_classifier(
            model,
            c4_validation_records,
            device,
            description='Best C4 checkpoint validation',
            show_progress=False,
            selection_policy=selection_policy,
        )
        c4_dir = output_dir / 'validation_c4'
        c4_dir.mkdir(parents=True, exist_ok=True)
        save_json(c4_dir / 'metrics.json', c4_metrics)
        write_csv(c4_dir / 'predictions.csv', c4_predictions)
        write_csv(c4_dir / 'quadrant_predictions.csv', c4_quadrants)
        save_prediction_metadata(
            c4_dir / 'checkpoint.json',
            c4_dir / 'predictions.csv',
            prediction_signature(c4_path, [row['lq_path'] for row in c4_validation_records]),
            {'weights': str(c4_path), 'epoch': c4_checkpoint['epoch'], 'update': c4_checkpoint['update']},
        )
        save_validation_figures(c4_metrics, c4_dir)

    plot_history(history, output_dir)

    save_json(
        output_dir / "summary.json",
        {
            **dataset_summary,
            "best": best_metrics,
            "best_c4": best_c4_metrics if c4_validation_records else None,
            "run_elapsed_seconds": time.monotonic() - start_time,
        },
    )
    print(f'Done. Best weights: {output_dir / "best.pt"}', flush=True)
    logger.close()


if __name__ == "__main__":
    main()
