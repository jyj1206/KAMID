import torch
import torch.nn.functional as F


def crop_kernel(kernel, size):
    if kernel.ndim != 2:
        raise ValueError("Kernel must be a 2D tensor.")
    if size <= 0 or size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number.")

    height, width = kernel.shape
    if size > height or size > width:
        raise ValueError(f"Crop size {size} exceeds kernel shape {kernel.shape}.")

    top = height // 2 - size // 2
    left = width // 2 - size // 2
    return kernel[top : top + size, left : left + size].clone()


def postprocess_kernel(kernel):
    if kernel.ndim != 2:
        raise ValueError("Kernel must be a 2D tensor.")
    if not torch.isfinite(kernel).all():
        raise ValueError("Kernel contains NaN or infinity.")

    kernel = kernel.clamp(min=0)
    total = kernel.sum()
    if total <= 0:
        raise ValueError("Kernel sum is zero after removing negative values.")
    return kernel / total


def apply_kernel(image, kernel):
    if image.ndim != 3:
        raise ValueError("Image must have shape (C, H, W).")
    if kernel.ndim != 2:
        raise ValueError("Kernel must be a 2D tensor.")

    height, width = kernel.shape
    if height % 2 == 0 or width % 2 == 0:
        raise ValueError("Kernel dimensions must be odd.")

    kernel = kernel.to(device=image.device, dtype=image.dtype)
    weight = kernel.flip((0, 1)).unsqueeze(0).unsqueeze(0)
    weight = weight.expand(image.shape[0], 1, height, width).contiguous()
    output = F.conv2d(image.unsqueeze(0), weight, padding=(height // 2, width // 2), groups=image.shape[0])
    return output.squeeze(0)


def expand_kernel_rotations(kernels, count):
    if count == 1:
        return kernels
    if count != 4 or kernels.shape[0] != 5:
        raise ValueError('C4 expansion requires five base kernels.')
    return torch.stack(
        [torch.rot90(kernel, rotation, (-2, -1)) for kernel in kernels for rotation in range(4)]
    )


def load_kernel_pool(path, assignments):
    import json

    import numpy as np

    from utils.utils_dataset_records import read_assignments
    from utils.utils_io import resolve, sha256

    path = resolve(path)
    kernels = np.load(path, allow_pickle=False)
    if (
        kernels.ndim != 3
        or kernels.shape[0] != 5
        or kernels.shape[1] != kernels.shape[2]
        or kernels.shape[1] % 2 != 1
        or not np.isfinite(kernels).all()
        or (kernels < 0).any()
    ):
        raise ValueError('Expected five finite nonnegative square kernels with odd size.')

    if not np.allclose(kernels.sum(axis=(1, 2)), 1, atol=1e-5):
        raise ValueError('Kernel sums must be one.')

    rows = read_assignments(assignments)
    scores_path = path.with_name('scores.json')
    scores = json.loads(scores_path.read_text())
    if scores['settings']['size'] != kernels.shape[1]:
        raise ValueError('Kernel size does not match scores.json.')
    labels = dict(zip(scores['image_ids'], scores['labels']))
    if (
        len(scores['labels']) != len(scores['image_ids'])
        or len(labels) != len(scores['image_ids'])
        or scores.get('error') is not None
    ):
        raise ValueError('Invalid kernel estimation results.')
    if labels != {row['image_id']: row['cluster_id'] for row in rows}:
        raise ValueError('Kernel class IDs do not match assignments.')
    for split, field in [('train', 'train_indices'), ('val', 'val_indices')]:
        ids = {scores['image_ids'][index] for index in scores[field]}
        if ids != {row['image_id'] for row in rows if row['split'] == split}:
            raise ValueError('Kernel estimation split differs from assignments.')

    return torch.from_numpy(kernels.astype(np.float32)), {
        'kernels_path': str(path),
        'kernels_sha256': sha256(path),
        'scores_sha256': sha256(scores_path),
    }


def estimation_border(config, size, method_border, default=None):
    if method_border == 0:
        return 0
    border = config['joint'].get('estimation_border', size // 2 if default is None else default)
    if border == 'radius':
        border = size // 2
    if type(border) is not int or border < size // 2:
        raise ValueError(f'Inner estimation border must be at least {size // 2} for size {size}.')
    return border
