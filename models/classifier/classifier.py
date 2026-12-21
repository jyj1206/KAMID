from torch import nn

from .modules import ClassificationHead, ResNetBackbone


class KernelClassifier(nn.Module):
    def __init__(
        self, num_classes=5, pretrained=False, weights_dir=None, freeze_bn_stats=True, backbone="resnet18"
    ):
        super().__init__()
        self.backbone = ResNetBackbone(pretrained=pretrained, weights_dir=weights_dir, name=backbone)
        self.head = ClassificationHead(self.backbone.out_channels, num_classes)
        self.freeze_bn_stats = freeze_bn_stats
        self.train()

    def forward(self, x):
        return self.head(self.backbone(x))

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_bn_stats:
            for module in self.backbone.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self
