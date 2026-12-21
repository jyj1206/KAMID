from torch import nn
from torch.nn import functional as F

from .kamid_block import KAMIDBlock


class NAFBackbone(nn.Module):
    def __init__(
        self,
        width=32,
        encoder_blocks=(1, 1, 1, 28),
        middle_blocks=1,
        decoder_blocks=(1, 1, 1, 1),
        embedding_dim=None,
        pooling='local',
        train_size=256,
        conditioning_stages=None,
        conditioning_blocks=None,
    ):
        super().__init__()
        if len(encoder_blocks) != 4 or len(decoder_blocks) != 4:
            raise ValueError('Expected four encoder and decoder stages.')
        if pooling not in ('local', 'global'):
            raise ValueError('pooling must be local or global.')
        self.conditioning_stages = (0, 1, 2, 3) if embedding_dim is not None else ()
        self.conditioning_blocks = {stage: (0,) for stage in self.conditioning_stages}
        if embedding_dim is not None:
            if not all(count > 0 for count in encoder_blocks):
                raise ValueError('KAMID requires a first block in every encoder stage.')
            if conditioning_stages is not None or conditioning_blocks is not None:
                stages = (
                    tuple(conditioning_stages)
                    if conditioning_stages is not None
                    else self.conditioning_stages
                )
                blocks = {
                    int(stage): tuple(indices) for stage, indices in (conditioning_blocks or {}).items()
                }
                if stages != self.conditioning_stages or blocks != self.conditioning_blocks:
                    raise ValueError('KAMID conditions the first block of each encoder stage.')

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
            self.encoders.append(
                nn.Sequential(
                    *[
                        KAMIDBlock(
                            channels,
                            pool_size,
                            embedding_dim if index in self.conditioning_blocks.get(level, ()) else None,
                        )
                        for index in range(count)
                    ]
                )
            )
            self.downs.append(nn.Conv2d(channels, 2 * channels, 2, stride=2))
            channels *= 2

        pool_size = max(1, base_size // 16) if pooling == 'local' else None
        self.middle_blks = nn.Sequential(*[KAMIDBlock(channels, pool_size) for _ in range(middle_blocks)])

        for stage, count in enumerate(decoder_blocks):
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(channels, 2 * channels, 1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            channels //= 2
            pool_size = max(1, base_size // 2 ** (3 - stage)) if pooling == 'local' else None
            self.decoders.append(nn.Sequential(*[KAMIDBlock(channels, pool_size) for _ in range(count)]))

        for level, blocks in enumerate(self.encoders):
            for block in blocks:
                block._pool_level = level
        for block in self.middle_blks:
            block._pool_level = 4
        for stage, blocks in enumerate(self.decoders):
            for block in blocks:
                block._pool_level = 3 - stage

    def forward(self, image, embedding=None, *, size_padding="zero"):
        height, width = image.shape[-2:]
        pad = (0, -width % self.padder_size, 0, -height % self.padder_size)
        mode = 'constant' if size_padding == 'zero' else size_padding
        padded = F.pad(image, pad, mode=mode) if pad[1] or pad[3] else image
        features = self.intro(padded)
        skips = []

        for stage, (encoder, down) in enumerate(zip(self.encoders, self.downs)):
            if stage in self.conditioning_stages and embedding is not None:
                for index, block in enumerate(encoder):
                    features = block(
                        features, embedding if index in self.conditioning_blocks[stage] else None
                    )
            else:
                features = encoder(features)

            skips.append(features)
            features = down(features)

        features = self.middle_blks(features)
        for decoder, up, skip in zip(self.decoders, self.ups, reversed(skips)):
            features = decoder(up(features) + skip)

        restored = self.ending(features) + padded
        return restored[:, :, :height, :width]
