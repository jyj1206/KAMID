from torch import nn
from torch.nn import functional as F

from .kamid_block import KAMIDBlock


class NAFBackbone(nn.Module):
    def __init__(
        self, width=32, encoder_blocks=(1, 1, 1, 28), middle_blocks=1,
        decoder_blocks=(1, 1, 1, 1), embedding_dim=None, pooling='local', train_size=256,
    ):
        super().__init__()
        if len(encoder_blocks) != 4 or len(decoder_blocks) != 4:
            raise ValueError('Expected four encoder and decoder stages.')
        if pooling not in ('local', 'global'):
            raise ValueError('pooling must be local or global.')

        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.padder_size = 16
        base_size = int(train_size * 1.5)

        channels = width
        for level, count in enumerate(encoder_blocks):
            pool_size = max(1, base_size // 2**level) if pooling == 'local' else None
            condition_dim = embedding_dim if level == 3 else None
            self.encoders.append(nn.Sequential(*[
                KAMIDBlock(channels, pool_size, condition_dim) for _ in range(count)
            ]))
            self.downs.append(nn.Conv2d(channels, 2 * channels, 2, stride=2))
            channels *= 2

        pool_size = max(1, base_size // 16) if pooling == 'local' else None
        self.middle_blks = nn.Sequential(*[
            KAMIDBlock(channels, pool_size) for _ in range(middle_blocks)
        ])

        for stage, count in enumerate(decoder_blocks):
            self.ups.append(nn.Sequential(
                nn.Conv2d(channels, 2 * channels, 1, bias=False),
                nn.PixelShuffle(2),
            ))
            channels //= 2
            pool_size = max(1, base_size // 2**(3 - stage)) if pooling == 'local' else None
            self.decoders.append(nn.Sequential(*[
                KAMIDBlock(channels, pool_size) for _ in range(count)
            ]))

    def forward(self, image, embedding=None):
        height, width = image.shape[-2:]
        padded = F.pad(image, (0, -width % 16, 0, -height % 16))
        features = self.intro(padded)
        skips = []

        for stage, (encoder, down) in enumerate(zip(self.encoders, self.downs)):
            if stage == 3 and embedding is not None:
                for block in encoder:
                    features = block(features, embedding)
            else:
                features = encoder(features)
            skips.append(features)
            features = down(features)

        features = self.middle_blks(features)
        for decoder, up, skip in zip(self.decoders, self.ups, reversed(skips)):
            features = decoder(up(features) + skip)

        restored = self.ending(features) + padded
        return restored[:, :, :height, :width]
