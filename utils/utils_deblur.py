import math
from copy import deepcopy

import torch
from torch.nn import functional as F

from .utils_runtime import lr_factor


class ModelEMA:
    def __init__(self, model, decay):
        if not 0 < decay < 1:
            raise ValueError('EMA decay must be between zero and one.')
        self.decay = decay
        self.model = deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        current = model.state_dict()
        for name, average in self.model.state_dict().items():
            value = current[name].detach()
            if average.is_floating_point():
                average.lerp_(value, 1 - self.decay)
            else:
                average.copy_(value)


def restoration_loss(prediction, target, mask, kind='l1'):
    difference = prediction.float() - target.float()
    counts = mask.sum((1, 2, 3)) * prediction.shape[1]
    l1 = ((difference.abs() * mask).sum((1, 2, 3)) / counts).mean()
    if kind == 'l1':
        return l1, l1
    if kind != 'psnr':
        raise ValueError(f'Unknown reconstruction loss: {kind}')
    mse = (difference.square() * mask).sum((1, 2, 3)) / counts
    return (10 / math.log(10)) * torch.log(mse + 1e-8).mean(), l1


def learning_rate(training, update):
    if training['scheduler'] == 'constant':
        return training['lr']
    return training['lr'] * lr_factor(
        update,
        training.get('schedule_iterations', training['iterations']),
        training.get('warmup_updates', 0),
        training.get('warmup_start_ratio', 0.01),
        training['min_lr'] / training['lr'],
    )


def gt_reblur_l1(restored, hq, kernels, mask=None):
    """Fixed-kernel L1 of the valid-support convolution of restoration error."""
    error = restored.float() - hq.float()
    kernels = kernels.detach().float()
    height, width = error.shape[-2:]
    kh, kw = kernels.shape[-2:]
    if kh % 2 != 1 or kw % 2 != 1 or kh > height or kw > width:
        raise ValueError('An odd kernel must fit inside the restoration crop.')
    grid = (height + kh - 1, width + kw - 1)
    convolution = torch.fft.irfft2(
        torch.fft.rfft2(error, s=grid) * torch.fft.rfft2(kernels[:, None], s=grid), s=grid
    )
    interior = convolution[..., kh - 1 : height, kw - 1 : width]
    valid = (
        torch.ones_like(interior[:, :1])
        if mask is None
        else (F.avg_pool2d(mask.float(), (kh, kw), stride=1) >= 1 - 1e-6).float()
    )
    counts = valid.sum((1, 2, 3)) * error.shape[1]
    if (counts == 0).any():
        raise ValueError('No valid reblur pixels remain.')
    return (interior.abs() * valid).sum((1, 2, 3)).div(counts).mean()


def adaptive_reblur_weight(
    main_loss, auxiliary_loss, last_layer, *, epsilon=1e-4, max_weight=1e4, scale=1.0, distributed=False
):
    """Balance reconstruction and reblur gradients at the last convolution."""
    main_gradient = torch.autograd.grad(main_loss, last_layer, retain_graph=True)[0].detach().float()
    auxiliary_gradient = (
        torch.autograd.grad(auxiliary_loss, last_layer, retain_graph=True)[0].detach().float()
    )

    if distributed:
        from torch import distributed as dist

        gradients = torch.stack((main_gradient, auxiliary_gradient))
        dist.all_reduce(gradients)
        main_gradient, auxiliary_gradient = gradients.div_(dist.get_world_size()).unbind()

    main_norm, auxiliary_norm = main_gradient.norm(), auxiliary_gradient.norm()
    weight = (main_norm / (auxiliary_norm + epsilon)).clamp(0, max_weight).detach() * scale
    if not torch.isfinite(weight):
        raise RuntimeError('Non-finite adaptive reblur weight.')
    return weight, main_gradient, auxiliary_gradient


def set_pooling(model, pooling, train_size=256):
    from torch import nn

    from models.kamid.modules.local_pool import LocalAvgPool2d

    if pooling not in ('global', 'local'):
        raise ValueError('Pooling must be global or local.')
    for module in model.modules():
        if hasattr(module, 'sca') and hasattr(module, 'conv1'):
            level = getattr(module, '_pool_level', None)
            if level is None:
                raise ValueError('Missing backbone pooling level.')
            module.sca[0] = (
                LocalAvgPool2d(max(1, int(train_size * 1.5) // 2**level))
                if pooling == 'local'
                else nn.AdaptiveAvgPool2d(1)
            )


def restore(model, image, kernel, tta='none', *, size_padding='zero'):
    if tta not in ('none', 'c4'):
        raise ValueError('TTA must be none or c4.')
    options = {} if size_padding == 'zero' else {'size_padding': size_padding}
    if tta == 'none':
        return model(image, kernel, **options)
    outputs = []
    for rotation in range(4):
        transformed_kernel = torch.rot90(kernel, rotation, (-2, -1)) if kernel is not None else None
        output = model(torch.rot90(image, rotation, (-2, -1)), transformed_kernel, **options)
        outputs.append(torch.rot90(output, -rotation, (-2, -1)))
    return torch.stack(outputs).mean(0)
