from torch import nn


class AdaLNModulation(nn.Module):
    def __init__(self, embedding_dim, channels):
        super().__init__()
        self.affine = nn.Linear(embedding_dim, 2 * channels)
        nn.init.zeros_(self.affine.weight)
        nn.init.zeros_(self.affine.bias)

    def forward(self, features, embedding):
        scale, shift = self.affine(embedding).chunk(2, dim=1)
        return features * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
