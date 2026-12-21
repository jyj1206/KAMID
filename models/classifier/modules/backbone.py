from pathlib import Path

import torch
from torch import nn
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    ResNet50_Weights,
    resnet18,
    resnet34,
    resnet50,
)

RESNET_BACKBONES = {
    'resnet18': (resnet18, ResNet18_Weights.IMAGENET1K_V1.url),
    'resnet34': (resnet34, ResNet34_Weights.IMAGENET1K_V1.url),
    'resnet50': (resnet50, ResNet50_Weights.IMAGENET1K_V1.url),
}


class ResNetBackbone(nn.Module):
    def __init__(self, pretrained=False, weights_dir=None, name="resnet18"):
        super().__init__()
        if name not in RESNET_BACKBONES:
            raise ValueError(f'Unknown classifier backbone: {name}')
        constructor, weights_url = RESNET_BACKBONES[name]
        network = constructor()
        self.out_channels = network.fc.in_features

        if pretrained:
            if weights_dir is None:
                raise ValueError('weights_dir is required for pretrained initialization.')
            folder = Path(weights_dir)
            folder.mkdir(parents=True, exist_ok=True)
            state = torch.hub.load_state_dict_from_url(
                weights_url,
                model_dir=str(folder),
                map_location='cpu',
                check_hash=True,
                weights_only=True,
            )
            network.load_state_dict(state)

        self.conv1 = network.conv1
        self.bn1 = network.bn1
        self.relu = network.relu
        self.maxpool = network.maxpool
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        self.layer4 = network.layer4

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)
