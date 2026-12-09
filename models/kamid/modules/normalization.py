import torch
from torch import nn


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, features):
        mean = features.mean(1, keepdim=True)
        variance = (features - mean).square().mean(1, keepdim=True)
        features = (features - mean) / (variance + self.eps).sqrt()
        return features * self.weight[None, :, None, None] + self.bias[None, :, None, None]
