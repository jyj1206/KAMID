import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def read_rgb(path):
    with Image.open(path) as image:
        if image.mode != 'RGB':
            raise ValueError(f'Expected RGB PNG: {path}')
        return np.asarray(image).copy()


def to_input(array):
    tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).float() / 255
    return (tensor - MEAN) / STD


def classifier_quadrants(image):
    height, width = image.shape[-2:]
    if height < 2 or width < 2:
        raise ValueError('Four quadrants require height and width of at least two.')
    middle_y, middle_x = height // 2, width // 2
    return (
        image[..., :middle_y, :middle_x],
        image[..., :middle_y, middle_x:],
        image[..., middle_y:, :middle_x],
        image[..., middle_y:, middle_x:],
    )


class ClassifierDataset(Dataset):
    def __init__(self, records, size, border, pad_small_images=False):
        self.records, self.size, self.border = records, size, border
        self.pad_small_images = pad_small_images

        for row in records:
            with Image.open(row['lq_path']) as image:
                if (
                    image.mode != 'RGB'
                    or min(image.size) <= 2 * border
                    or (not pad_small_images and min(image.size) < size + 2 * border)
                ):
                    raise ValueError(f'Cannot crop {size} with border {border}: {row["lq_path"]}')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        size = self.size
        row = self.records[index]
        array = np.ascontiguousarray(np.rot90(read_rgb(row['lq_path']), row.get('image_rotation_id', 0)))

        if self.pad_small_images and min(array.shape[:2]) < size + 2 * self.border:
            if self.border:
                array = array[self.border : -self.border, self.border : -self.border]
            height, width = array.shape[:2]
            array = np.pad(
                array, ((0, max(0, size - height)), (0, max(0, size - width)), (0, 0)), mode='reflect'
            )
            y = int(torch.randint(0, array.shape[0] - size + 1, ()).item())
            x = int(torch.randint(0, array.shape[1] - size + 1, ()).item())
            return to_input(array[y : y + size, x : x + size]), row['cluster_id']

        height, width = array.shape[:2]
        y = int(torch.randint(self.border, height - self.border - size + 1, ()).item())
        x = int(torch.randint(self.border, width - self.border - size + 1, ()).item())
        return to_input(array[y : y + size, x : x + size]), row['cluster_id']


class EpochBatchSampler(Sampler):
    def __init__(self, records, batch_size, seed):
        if not records or type(batch_size) is not int or batch_size < 1:
            raise ValueError('A nonempty dataset and positive integer batch size are required.')
        self.count, self.batch_size = len(records), batch_size
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return (self.count + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        indices = rng.permutation(self.count)
        for start in range(0, self.count, self.batch_size):
            yield indices[start : start + self.batch_size].tolist()
