import math

import torch
from torch import nn
from torch.nn import functional as F

from .wiener import WienerFilter


class HQSFilter(nn.Module):
    def __init__(
        self,
        lambda_weight=0.003,
        rho_start=0.01,
        rho_end=10.0,
        stages=8,
        steps_per_stage=20,
        padding=64,
        boundary="reflect",
    ):
        super().__init__()
        values = (lambda_weight, rho_start, rho_end)
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError('Lambda and rho must be finite and positive.')
        if rho_end < rho_start:
            raise ValueError('rho_end must be at least rho_start.')
        if any(type(value) is not int or value < 1 for value in (stages, steps_per_stage)):
            raise ValueError('Stages and steps_per_stage must be positive integers.')
        if type(padding) is not int or padding < 0:
            raise ValueError('Padding must be a nonnegative integer.')
        self.lambda_weight = float(lambda_weight)
        self.rho_start = float(rho_start)
        self.rho_end = float(rho_end)
        self.stages = stages
        self.steps_per_stage = steps_per_stage
        if boundary not in ("reflect", "replicate"):
            raise ValueError("Boundary must be reflect or replicate.")
        self.boundary = boundary
        self.padding = padding

    @staticmethod
    def gradient(image):
        return torch.roll(image, -1, -1) - image, torch.roll(image, -1, -2) - image

    @staticmethod
    def adjoint(horizontal, vertical):
        return torch.roll(horizontal, 1, -1) - horizontal + torch.roll(vertical, 1, -2) - vertical

    @staticmethod
    def shrink(horizontal, vertical, threshold):
        magnitude = torch.sqrt(horizontal.square() + vertical.square())
        scale = (1 - threshold / magnitude.clamp_min(torch.finfo(magnitude.dtype).tiny)).clamp_min(0)
        return horizontal * scale, vertical * scale

    def forward(self, image, kernels):
        if image.ndim != 4 or kernels.ndim != 3 or image.shape[0] != kernels.shape[0]:
            raise ValueError('Expected NCHW images and one NHW kernel per image.')
        height, width = image.shape[-2:]
        border = min(self.padding, height - 1, width - 1)
        observed = F.pad(image.float(), (border,) * 4, mode=self.boundary) if border else image.float()
        shape = observed.shape[-2:]
        transfer = WienerFilter.psf_to_otf(kernels.float(), shape)[:, None]
        rhs = transfer.conj() * torch.fft.rfft2(observed)
        power = transfer.abs().square()
        fy = torch.fft.fftfreq(shape[0], device=image.device)[:, None]
        fx = torch.fft.rfftfreq(shape[1], device=image.device)[None, :]
        laplacian = 4 * (torch.sin(torch.pi * fy).square() + torch.sin(torch.pi * fx).square())
        horizontal = torch.zeros_like(observed)
        vertical = torch.zeros_like(observed)
        schedule = [
            self.rho_start * (self.rho_end / self.rho_start) ** (index / max(1, self.stages - 1))
            for index in range(self.stages)
        ]

        for rho in schedule:
            denominator = (power + rho * laplacian).clamp_min(torch.finfo(observed.dtype).tiny)
            for _ in range(self.steps_per_stage):
                prior = torch.fft.rfft2(self.adjoint(horizontal, vertical))
                restored = torch.fft.irfft2((rhs + rho * prior) / denominator, s=shape)
                gx, gy = self.gradient(restored)
                horizontal, vertical = self.shrink(gx, gy, self.lambda_weight / rho)

        return restored[..., border : border + height, border : border + width]
