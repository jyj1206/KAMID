from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Backbone(nn.Module):
    out_channels = 512

    def __init__(self, pretrained=False, weights_dir=None):
        super().__init__()
        network = resnet18(weights=None)
        if pretrained:
            if weights_dir is None:
                raise ValueError('weights_dir is required for pretrained initialization.')
            folder = Path(weights_dir)
            folder.mkdir(parents=True, exist_ok=True)
            state = torch.hub.load_state_dict_from_url(
                ResNet18_Weights.IMAGENET1K_V1.url,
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
