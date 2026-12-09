import math
import random

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_runtime(runtime, device=None):
    requested = device or runtime['device']
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(requested)
    if device.type not in ('cuda', 'cpu'):
        raise ValueError('Only CPU and CUDA devices are supported.')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use --device cpu.')
    torch.set_num_threads(int(runtime['num_threads']))
    torch.backends.cudnn.benchmark = False
    seed_all(runtime['seed'])
    return device


def lr_factor(update, total_updates, warmup_updates, start_ratio, minimum_ratio):
    if warmup_updates and update <= warmup_updates:
        progress = (update - 1) / max(1, warmup_updates - 1)
        return start_ratio + (1 - start_ratio) * progress

    if warmup_updates:
        progress = (update - warmup_updates) / (total_updates - warmup_updates)
    else:
        progress = (update - 1) / max(1, total_updates - 1)

    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return minimum_ratio + (1 - minimum_ratio) * cosine
