import torch
from torch import nn

from .modules.backbone import NAFBackbone
from .modules.kernel_encoder import KernelEncoder


class KAMID(nn.Module):
    def __init__(
        self,
        conditioning=True,
        embedding_dim=32,
        kernel_size=41,
        kernel_input='assigned',
        kernel_encoder='mlp',
        **backbone,
    ):
        super().__init__()
        if kernel_input not in ('assigned', 'constant', 'mean') or (
            kernel_input != 'assigned' and not conditioning
        ):
            raise ValueError('Constant kernels require conditioning.')
        if not conditioning and kernel_encoder != 'mlp':
            raise ValueError('A custom kernel encoder requires conditioning.')
        self.kernel_input = kernel_input
        if kernel_input != 'assigned':
            self.register_buffer(
                'constant_kernel', torch.full((1, kernel_size, kernel_size), 1 / kernel_size**2)
            )
        self.kernel_encoder = (
            KernelEncoder(kernel_size, embedding_dim, kernel_encoder) if conditioning else None
        )
        self.backbone = NAFBackbone(
            embedding_dim=embedding_dim if conditioning else None,
            **backbone,
        )

    def forward(self, image, kernels=None, *, size_padding="zero"):
        embedding = None
        if self.kernel_encoder is not None:
            if kernels is None or kernels.shape[0] != image.shape[0]:
                raise ValueError('One kernel per input image is required.')
            if self.kernel_input != 'assigned':
                kernels = self.constant_kernel.expand(image.shape[0], -1, -1)
            embedding = self.kernel_encoder(kernels)
        return self.backbone(image, embedding, size_padding=size_padding)
