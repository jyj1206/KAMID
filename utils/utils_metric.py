import torch


def psnr(pred, target, color_space="rgb"):
    from torchmetrics.functional.image import peak_signal_noise_ratio

    pred, target = _prepare_images(pred, target, color_space)

    return peak_signal_noise_ratio(
        pred,
        target,
        data_range=1.0,
        reduction="elementwise_mean",
        dim=(1, 2, 3),
    ).item()


def ssim(pred, target, color_space="rgb"):
    from torchmetrics.image import StructuralSimilarityIndexMeasure

    pred, target = _prepare_images(pred, target, color_space)

    metric = StructuralSimilarityIndexMeasure(
        data_range=1.0
    ).to(pred.device)

    return metric(pred, target).item()


def lpips(pred, target, metric=None, net_type="alex"):
    pred = _to_nchw(pred)
    target = _to_nchw(target).to(device=pred.device, dtype=pred.dtype)

    if metric is None:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        metric = LearnedPerceptualImagePatchSimilarity(
            net_type=net_type,
            normalize=True,
        ).to(pred.device)

    metric.eval()

    with torch.no_grad():
        return metric(pred, target).item()


def metrics_from_images(
    pred,
    target,
    color_space="rgb",
    use_lpips=False,
    lpips_metric=None,
):
    results = {
        "psnr": psnr(pred, target, color_space=color_space),
        "ssim": ssim(pred, target, color_space=color_space),
    }

    if use_lpips:
        results["lpips"] = lpips(
            pred,
            target,
            metric=lpips_metric,
        )

    return results


def _prepare_images(pred, target, color_space):
    pred = _to_nchw(pred)
    target = _to_nchw(target).to(device=pred.device, dtype=pred.dtype)

    if pred.shape != target.shape:
        raise ValueError(
            f"Image shape mismatch: {pred.shape} != {target.shape}"
        )

    if color_space.lower() == "y":
        pred = _rgb_to_y(pred)
        target = _rgb_to_y(target)

    elif color_space.lower() != "rgb":
        raise ValueError(f"Unsupported color space: {color_space}")

    return pred, target


def _to_nchw(image):
    if not torch.is_tensor(image):
        image = torch.as_tensor(image)

    is_uint8 = image.dtype == torch.uint8
    image = image.float()

    if is_uint8:
        image = image / 255.0

    if image.ndim == 2:
        image = image.unsqueeze(0).unsqueeze(0)

    elif image.ndim == 3:
        if image.shape[0] in (1, 3):
            image = image.unsqueeze(0)
        elif image.shape[-1] in (1, 3):
            image = image.permute(2, 0, 1).unsqueeze(0)
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")

    elif image.ndim == 4:
        if image.shape[1] in (1, 3):
            pass
        elif image.shape[-1] in (1, 3):
            image = image.permute(0, 3, 1, 2)
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")

    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    return image.contiguous().clamp(0, 1)


def _rgb_to_y(image):
    if image.size(1) == 1:
        return image

    if image.size(1) != 3:
        raise ValueError(f"Expected 1 or 3 channels, got {image.size(1)}")

    r = image[:, 0:1]
    g = image[:, 1:2]
    b = image[:, 2:3]

    return 0.256789 * r + 0.504129 * g + 0.097906 * b + 16.0 / 255.0


def classification_confusion_matrix(predictions, targets, num_classes=5):
    predictions = torch.as_tensor(predictions, dtype=torch.long).cpu()
    targets = torch.as_tensor(targets, dtype=torch.long).cpu()
    if predictions.ndim != 1 or predictions.shape != targets.shape or not targets.numel():
        raise ValueError('Predictions and targets must be nonempty vectors of equal length.')
    if ((predictions < 0) | (predictions >= num_classes) | (targets < 0) | (targets >= num_classes)).any():
        raise ValueError('Class IDs are out of range.')
    return torch.bincount(targets * num_classes + predictions, minlength=num_classes**2).reshape(num_classes, num_classes)


def classification_metrics(logits, targets, num_classes=5):
    import torch.nn.functional as F

    logits = torch.as_tensor(logits).detach().float().cpu()
    targets = torch.as_tensor(targets, dtype=torch.long).cpu()
    if logits.ndim != 2 or logits.shape != (targets.numel(), num_classes):
        raise ValueError('Logits must have shape (N, num_classes).')
    if not torch.isfinite(logits).all():
        raise ValueError('Logits contain non-finite values.')
    confusion = classification_confusion_matrix(logits.argmax(1), targets, num_classes)
    counts = confusion.sum(1)
    if (counts == 0).any():
        raise ValueError('Validation must contain every class.')
    return {
        'count': targets.numel(),
        'accuracy': confusion.diagonal().sum().item() / targets.numel(),
        'cross_entropy': F.cross_entropy(logits, targets).item(),
        'per_class_accuracy': (confusion.diagonal().double() / counts).tolist(),
        'confusion_matrix': confusion.tolist(),
        'confusion_axes': 'rows=target, columns=prediction',
    }


def restoration_summary(rows):
    import math

    if not rows:
        raise ValueError('No restoration scores to summarize.')
    summary = {'count': len(rows)}
    for key in ('psnr', 'ssim', 'input_psnr', 'input_ssim'):
        mean = sum(row[key] for row in rows) / len(rows)
        if math.isnan(mean):
            raise ValueError(f'Invalid {key}.')
        summary[key] = mean if math.isfinite(mean) else str(mean)
    return summary
