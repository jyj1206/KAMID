from pathlib import Path

from datasets.paired_image_datasets import PairedImageDataset
from datasets.transforms import get_transforms


def build_dataset(hq_dir, lq_dir, patch_size=None, transform=None):
    hq_dir = Path(hq_dir).resolve()
    lq_dir = Path(lq_dir).resolve()

    if hq_dir.parent != lq_dir.parent:
        raise ValueError("HQ and LQ directories must share the same split directory.")

    if transform is None:
        transform = get_transforms("validation")

    dataset = PairedImageDataset(root_dir=hq_dir.parent.parent, split=hq_dir.parent.name, patch_size=patch_size, transform=transform, gt_dir=hq_dir.name, lq_dir=lq_dir.name)

    return dataset

def build_deblur_records(config):
    import json
    from datasets.classifier_dataset import build_records, read_synthetic_records
    from utils.utils_io import resolve, sha256

    sources = config['dataset']['sources']
    training_mode = config.get('training', {}).get('mode', 'split')
    if training_mode not in ('split', 'final'):
        raise ValueError('training.mode must be split or final.')
    if training_mode != 'final' and config['dataset'].get('validation_synthetic_dir'):
        raise ValueError('validation_synthetic_dir is only allowed for final training.')
    mode = 'original_plus_synthetic' if 'synthetic' in sources else 'original'
    train, validation, provenance = build_records(config, mode)
    kernel_hash = sha256(resolve(config['kernel']['path'])) if config.get('kernel') else None
    if mode == 'original_plus_synthetic':
        if provenance['synthetic_settings']['kernels_sha256'] != kernel_hash:
            raise ValueError('Synthetic images were generated with a different kernel pool.')

    for row in train + validation:
        row['hq_sha256'] = sha256(row['hq_path'])

    if 'div2k' in sources:
        folder = resolve(config['dataset']['div2k_synthetic_dir']).resolve()
        manifest_path = folder / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        settings = manifest['settings']
        if settings.get('source_split', 'train') != 'train':
            raise ValueError('External synthetic data must be training-only.')
        if settings.get('source') != 'div2k_train' or settings['kernels_sha256'] != kernel_hash:
            raise ValueError('Expected external DIV2K train images with the same kernel pool.')
        if settings['assignments_sha256'] != provenance['assignments_sha256']:
            raise ValueError('External synthetic data uses a different split or class indexing.')

        forbidden = {row['hq_sha256'] for row in train + validation}
        pairs = set()
        source_hashes = {}
        for row in manifest['images']:
            if row.get('split') != 'train':
                raise ValueError('External synthetic records must be training-only.')
            image_id, cluster = row['image_id'], row['cluster_id']
            if len(image_id) != 4 or not image_id.isdigit() or not 1 <= int(image_id) <= 800:
                raise ValueError('External source must be DIV2K train (0001..0800).')
            if type(cluster) is not int or cluster not in range(5) or (image_id, cluster) in pairs:
                raise ValueError('Invalid or duplicate external synthetic record.')
            pairs.add((image_id, cluster))
            hq = resolve(row['hq_path']).resolve()
            if str(hq) not in source_hashes:
                source_hashes[str(hq)] = sha256(hq)
            if source_hashes[str(hq)] != row['hq_sha256'] or row['hq_sha256'] in forbidden:
                raise ValueError('External HQ changed or overlaps with the task data.')
            lq = (folder / row['lq_path']).resolve()
            if not lq.is_relative_to(folder) or sha256(lq) != row['lq_sha256']:
                raise ValueError('External synthetic image changed.')
            train.append({**row, 'hq_path': str(hq), 'lq_path': str(lq), 'source': 'div2k'})

        source_ids = {image_id for image_id, _ in pairs}
        if pairs != {(image_id, cluster) for image_id in source_ids for cluster in range(5)}:
            raise ValueError('Every external image must have all five kernel classes.')
        if len(source_ids) != config['dataset']['div2k_count']:
            raise ValueError('External image count differs from dataset.div2k_count.')
        provenance['div2k_manifest_sha256'] = sha256(manifest_path)
        provenance['div2k_settings'] = settings

    if training_mode == 'final':
        train.extend(validation)
        if 'synthetic' in sources:
            folder = config['dataset'].get('validation_synthetic_dir')
            if not folder:
                raise ValueError('Final synthetic training requires dataset.validation_synthetic_dir.')
            synthetic, settings, digest = read_synthetic_records(config, validation, folder, split='val')
            if settings['kernels_sha256'] != kernel_hash:
                raise ValueError('Validation synthetic images use a different kernel pool.')
            # Both pools must use the same generation recipe, except for HQs/split.
            for key in ('seed', 'sigma_min', 'sigma_max', 'boundary', 'operation', 'clip',
                        'storage', 'exclude_original_class'):
                if settings.get(key) != provenance['synthetic_settings'].get(key):
                    raise ValueError(f'Train and validation synthetic settings differ: {key}')
            train.extend(synthetic)
            provenance['validation_synthetic_manifest_sha256'] = digest
            provenance['validation_synthetic_settings'] = settings
        provenance['training_mode'] = 'final'
        validation = []
    return train, validation, provenance


class RandomBatchSampler:
    def __init__(self, size, batch_size, iterations, seed, start=0):
        if size < 1 or batch_size < 1 or not 0 <= start <= iterations:
            raise ValueError('Invalid dataset size, batch size or iteration range.')
        self.size = size
        self.batch_size = batch_size
        self.iterations = iterations
        self.seed = seed
        self.start = start

    def __len__(self):
        return self.iterations - self.start

    def __iter__(self):
        import random

        current_pass = None
        indices = []
        for iteration in range(self.start, self.iterations):
            crop_rng = random.Random(self.seed + iteration)
            batch = []
            for position in range(self.batch_size):
                pass_index, offset = divmod(iteration * self.batch_size + position, self.size)
                if pass_index != current_pass:
                    indices = list(range(self.size))
                    random.Random(self.seed + pass_index).shuffle(indices)
                    current_pass = pass_index
                batch.append((indices[offset], crop_rng.randrange(2**63)))
            yield batch
