import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler

from utils.utils_io import resolve, sha256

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


def read_assignments(path):
    with resolve(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    required = {'image_id', 'hq_path', 'lq_path', 'cluster_id', 'split'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('Invalid assignments.csv fields.')
    seen = set()
    for row in rows:
        if row['image_id'] in seen or Path(row['image_id']).name != row['image_id']:
            raise ValueError('Image IDs must be unique safe filenames.')
        seen.add(row['image_id'])
        row['cluster_id'] = int(row['cluster_id'])
        if row['split'] not in ('train', 'val') or row['cluster_id'] not in range(5):
            raise ValueError('Invalid split or class ID.')
        for key in ('hq_path', 'lq_path'):
            row[key] = str(resolve(row[key]).resolve())
        if not Path(row['lq_path']).is_file():
            raise FileNotFoundError(row['lq_path'])
    for split in ('train', 'val'):
        if {r['cluster_id'] for r in rows if r['split'] == split} != set(range(5)):
            raise ValueError(f'{split} must contain every class.')
    return rows


def read_synthetic_records(config, originals, folder, split='train'):
    """Verify a synthetic pool against exactly one original assignment split."""
    if split not in ('train', 'val') or any(row['split'] != split for row in originals):
        raise ValueError('Synthetic sources must belong to the requested assignment split.')
    folder = resolve(folder)
    path = folder / 'manifest.json'
    if not path.exists():
        raise FileNotFoundError(f'Generate {split} synthetic data first: {path}')
    manifest = json.loads(path.read_text())
    if manifest['settings'].get('source_split', 'train') != split:
        raise ValueError(f'Expected {split} synthetic data; validation data cannot enter split training.')
    if manifest['settings']['assignments_sha256'] != sha256(resolve(config['dataset']['assignments'])):
        raise ValueError('Synthetic data and assignments do not match. Regenerate in a new directory.')
    configured_kernels = config.get('synthetic', {}).get('kernels')
    if configured_kernels and manifest['settings']['kernels_sha256'] != sha256(resolve(configured_kernels)):
        raise ValueError('Synthetic data uses a different kernel pool. Regenerate with the configured kernels.')
    expected = {(r['image_id'], c): r for r in originals for c in range(5) if c != r['cluster_id']}
    actual, records = set(), []
    for record in manifest['images']:
        if record.get('split') != split:
            raise ValueError(f'Synthetic records must belong to {split}.')
        key = (record['image_id'], record['cluster_id'])
        if key not in expected or key in actual:
            raise ValueError('Unexpected/duplicate synthetic image, or validation leakage.')
        actual.add(key)
        source = expected[key]
        if record['hq_sha256'] != sha256(source['hq_path']):
            raise ValueError('HQ source changed since synthetic generation.')
        lq = (folder / record['lq_path']).resolve()
        if not lq.is_relative_to(folder.resolve()) or sha256(lq) != record['lq_sha256']:
            raise ValueError('Invalid or changed synthetic image.')
        records.append({**source, **record, 'lq_path': str(lq), 'hq_path': source['hq_path'], 'source': 'synthetic'})
    if actual != set(expected):
        raise ValueError('Synthetic manifest must contain exactly four alternate kernels per source image.')
    return records, manifest['settings'], sha256(path)


def build_records(config, mode):
    assignments = resolve(config['dataset']['assignments'])
    rows = read_assignments(assignments)
    for row in rows:
        row['lq_sha256'] = sha256(row['lq_path'])
        row['source'] = 'original'
    train = [dict(r) for r in rows if r['split'] == 'train']
    val = [dict(r) for r in rows if r['split'] == 'val']
    provenance = {'assignments_sha256': sha256(assignments)}
    if mode == 'original_plus_synthetic':
        synthetic, settings, digest = read_synthetic_records(config, train, config['dataset']['synthetic_dir'])
        train.extend(synthetic)
        provenance['synthetic_manifest_sha256'] = digest
        provenance['synthetic_settings'] = settings
    return train, val, provenance


class ClassifierDataset(Dataset):
    def __init__(self, records, size, border):
        self.records, self.size, self.border = records, size, border
        for row in records:
            with Image.open(row['lq_path']) as image:
                if image.mode != 'RGB' or min(image.size) < size + 2 * border:
                    raise ValueError(f'Cannot crop {size} with border {border}: {row["lq_path"]}')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        array = read_rgb(row['lq_path'])
        height, width = array.shape[:2]
        y = int(torch.randint(self.border, height - self.border - self.size + 1, ()).item())
        x = int(torch.randint(self.border, width - self.border - self.size + 1, ()).item())
        return to_input(array[y:y+self.size, x:x+self.size]), row['cluster_id']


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
            yield indices[start:start + self.batch_size].tolist()
