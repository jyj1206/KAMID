from torch import nn

from .modules.backbone import NAFBackbone
from .modules.kernel_encoder import KernelEncoder


class KAMID(nn.Module):
    def __init__(self, conditioning=True, embedding_dim=32, kernel_size=31, **backbone):
        super().__init__()
        self.kernel_encoder = KernelEncoder(kernel_size, embedding_dim) if conditioning else None
        self.backbone = NAFBackbone(
            embedding_dim=embedding_dim if conditioning else None,
            **backbone,
        )

    def forward(self, image, kernels=None):
        embedding = None
        if self.kernel_encoder is not None:
            if kernels is None or kernels.shape[0] != image.shape[0]:
                raise ValueError('One kernel per input image is required.')
            embedding = self.kernel_encoder(kernels)
        return self.backbone(image, embedding)
