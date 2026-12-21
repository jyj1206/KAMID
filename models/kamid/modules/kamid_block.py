import torch
from torch import nn

from .adaln import AdaLNModulation
from .local_pool import LocalAvgPool2d
from .normalization import LayerNorm2d


class SimpleGate(nn.Module):
    def forward(self, features):
        first, second = features.chunk(2, dim=1)
        return first * second


class KAMIDBlock(nn.Module):
    def __init__(self, channels, pool_size=None, embedding_dim=None):
        super().__init__()
        expanded = channels * 2
        self.norm1 = LayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, expanded, 1)
        self.conv2 = nn.Conv2d(expanded, expanded, 3, padding=1, groups=expanded)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            LocalAvgPool2d(pool_size) if pool_size else nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1),
        )
        self.conv3 = nn.Conv2d(channels, channels, 1)
        self.dropout1 = nn.Identity()
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

        self.norm2 = LayerNorm2d(channels)
        self.conv4 = nn.Conv2d(channels, expanded, 1)
        self.conv5 = nn.Conv2d(channels, channels, 1)
        self.dropout2 = nn.Identity()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

        self.adaln1 = AdaLNModulation(embedding_dim, channels) if embedding_dim else None
        self.adaln2 = AdaLNModulation(embedding_dim, channels) if embedding_dim else None

    def forward(self, features, embedding=None):
        branch = self.norm1(features)
        if self.adaln1 is not None:
            branch = self.adaln1(branch, embedding)
        branch = self.conv1(branch)
        branch = self.sg(self.conv2(branch))
        branch = branch * self.sca(branch)
        features = features + self.dropout1(self.conv3(branch)) * self.beta

        branch = self.norm2(features)
        if self.adaln2 is not None:
            branch = self.adaln2(branch, embedding)
        branch = self.conv5(self.sg(self.conv4(branch)))
        return features + self.dropout2(branch) * self.gamma
