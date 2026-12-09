from torch import nn
from torch.nn import functional as F


class LocalAvgPool2d(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, features):
        height, width = features.shape[-2:]
        if self.kernel_size >= max(height, width):
            return F.adaptive_avg_pool2d(features, 1)

        window_h = min(height, self.kernel_size)
        window_w = min(width, self.kernel_size)
        integral = features.float().cumsum(-1).cumsum(-2)
        integral = F.pad(integral, (1, 0, 1, 0))
        pooled = (
            integral[:, :, window_h:, window_w:]
            + integral[:, :, :-window_h, :-window_w]
            - integral[:, :, :-window_h, window_w:]
            - integral[:, :, window_h:, :-window_w]
        ) / (window_h * window_w)

        top = (window_h - 1) // 2
        left = (window_w - 1) // 2
        pooled = F.pad(
            pooled,
            (left, window_w - 1 - left, top, window_h - 1 - top),
            mode='replicate',
        )
        return pooled.to(features.dtype)
