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