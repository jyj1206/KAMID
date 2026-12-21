import random


class IterationBatchSampler:
    def __init__(self, size, batch_size, iterations, seed, start=0, *, rank=0, world_size=1):
        if size < 1 or batch_size < 1 or not 0 <= start <= iterations:
            raise ValueError('Invalid dataset size, batch size or iteration range.')
        self.size = size
        self.batch_size = batch_size
        self.iterations = iterations
        self.seed = seed
        self.start = start
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError('Invalid batch sampler rank or world size.')
        self.global_batch_size = batch_size * world_size
        self.local_offset = rank * batch_size

    def __len__(self):
        return self.iterations - self.start

    def __iter__(self):
        shuffled_pass = None
        shuffled_indices = []
        for iteration in range(self.start, self.iterations):
            crop_rng = random.Random(self.seed + iteration)
            rank_batch = []
            for batch_position in range(self.global_batch_size):
                pass_index, pass_offset = divmod(
                    iteration * self.global_batch_size + batch_position, self.size
                )
                if pass_index != shuffled_pass:
                    shuffled_indices = list(range(self.size))
                    random.Random(self.seed + pass_index).shuffle(shuffled_indices)
                    shuffled_pass = pass_index

                crop_seed = crop_rng.randrange(2**63)
                if self.local_offset <= batch_position < self.local_offset + self.batch_size:
                    rank_batch.append((shuffled_indices[pass_offset], crop_seed))

            yield rank_batch
