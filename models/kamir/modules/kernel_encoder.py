from torch import nn


class KernelEncoder(nn.Module):
    def __init__(self, kernel_size=31, embedding_dim=32):
        super().__init__()
        self.kernel_size = kernel_size
        self.layers = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(kernel_size * kernel_size, 128),
            nn.GELU(),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, kernels):
        if kernels.ndim != 3 or kernels.shape[1:] != (self.kernel_size, self.kernel_size):
            raise ValueError(f'Expected kernels shaped (N, {self.kernel_size}, {self.kernel_size}).')
        return self.layers(kernels)
