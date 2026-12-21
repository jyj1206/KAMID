import math

import torch
from torch import nn
from torch.nn import functional as F


class WienerFilter(nn.Module):
    def __init__(self, eta=0.001, padding=64, boundary="reflect"):
        super().__init__()
        if not math.isfinite(eta) or eta <= 0 or type(padding) is not int or padding < 0:
            raise ValueError('eta must be positive and padding must be nonnegative.')
        self.eta = float(eta)
        if boundary not in ("reflect", "replicate"):
            raise ValueError("Boundary must be reflect or replicate.")
        self.boundary = boundary
        self.padding = int(padding)

    @staticmethod
    def psf_to_otf(kernels, image_size):
        height, width = image_size
        kernel_h, kernel_w = kernels.shape[-2:]
        if kernel_h > height or kernel_w > width:
            raise ValueError('Kernel must fit inside the Fourier grid.')
        padded = F.pad(kernels, (0, width - kernel_w, 0, height - kernel_h))
        padded = torch.roll(padded, (-(kernel_h // 2), -(kernel_w // 2)), dims=(-2, -1))
        return torch.fft.rfft2(padded)

    def forward(self, image, kernels):
        if image.shape[0] != kernels.shape[0]:
            raise ValueError('One kernel per image is required.')
        height, width = image.shape[-2:]
        border = min(self.padding, height - 1, width - 1)
        padded = F.pad(image.float(), (border,) * 4, mode=self.boundary) if border else image.float()
        transfer = self.psf_to_otf(kernels.float(), padded.shape[-2:])[:, None]
        spectrum = torch.fft.rfft2(padded)
        restored = torch.fft.irfft2(
            transfer.conj() * spectrum / (transfer.abs().square() + self.eta),
            s=padded.shape[-2:],
        )
        return restored[:, :, border : border + height, border : border + width]
