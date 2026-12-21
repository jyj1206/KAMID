import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


class ReconstructionDetails(nn.Module):
    def __init__(self, weights, device, *, distributed=False):
        super().__init__()
        self.distributed = distributed
        self.use_fft = 'fft' in weights

        if 'ssim' in weights:
            # Separable 11x11 Gaussian, using the single-scale SSIM defaults.
            offsets = torch.arange(-5, 6, dtype=torch.float32, device=device)
            window = torch.softmax(-offsets.square() / (2 * 1.5**2), dim=0)
            self.register_buffer('ssim_window', window.reshape(1, 1, 1, 11).repeat(15, 1, 1, 1))

    def ssim_loss_sum(self, prediction, target, valid):
        moments = torch.cat(
            (prediction, target, prediction.square(), target.square(), prediction * target), dim=1
        )
        moments = F.conv2d(moments, self.ssim_window, groups=moments.size(1))
        moments = F.conv2d(moments, self.ssim_window.transpose(-1, -2), groups=moments.size(1))
        mean_pred, mean_target, second_pred, second_target, cross = moments.chunk(5, dim=1)
        square_pred, square_target = mean_pred.square(), mean_target.square()
        cross_mean = mean_pred * mean_target
        luminance = (2 * cross_mean + 0.01**2) / (square_pred + square_target + 0.01**2)
        structure = (2 * (cross - cross_mean) + 0.03**2) / (
            second_pred - square_pred + second_target - square_target + 0.03**2
        )
        return ((1 - luminance * structure) * valid).sum()

    def masked_mean(self, numerator, denominator):
        if self.distributed:
            from torch import distributed as dist

            denominator = denominator.detach().clone()
            dist.all_reduce(denominator)
            numerator = numerator * dist.get_world_size()
        return numerator / denominator.clamp_min(1)

    def forward(self, restored, target, mask):
        target = target.detach().float()
        terms = {}

        if hasattr(self, 'ssim_window'):
            valid = F.avg_pool2d(mask.float(), 11, stride=1).eq(1)
            sums = [
                checkpoint(self.ssim_loss_sum, a, b, c, use_reentrant=False)
                for a, b, c in zip(restored.float().split(8), target.split(8), valid.split(8))
            ]
            terms['ssim'] = self.masked_mean(torch.stack(sums).sum(), target.size(1) * valid.sum())

        if self.use_fft:
            # MIMO-UNet's component-wise L1 on the full, unnormalized FFT.
            error = torch.where(mask.bool(), restored.float() - target, 0.0)
            spectrum = torch.fft.fft2(error, norm='backward')
            terms['fft'] = torch.view_as_real(spectrum).abs().mean()
        return terms
