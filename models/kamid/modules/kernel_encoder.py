from torch import nn


class KernelEncoder(nn.Module):
    def __init__(self, kernel_size=41, embedding_dim=32, architecture='mlp'):
        super().__init__()
        self.kernel_size = kernel_size
        if architecture != 'mlp':
            raise ValueError(f'Unknown kernel encoder: {architecture}')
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
