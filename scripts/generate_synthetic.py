import argparse
import hashlib
import json

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

from datasets.classifier_dataset import read_assignments, read_rgb
from kernel_estimation.kernel_ops import load_kernel_pool
from utils.utils_config import load_config
from utils.utils_io import resolve, save_json, sha256


def blur_rgb(image, kernel):
    radius = kernel.shape[0] // 2
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode='reflect')
    return fftconvolve(padded, kernel[:, :, None], mode='valid', axes=(0, 1))


def load_sources(config, assignment_rows, split='train'):
    """Select one task split, or external DIV2K training HQs."""
    if split not in ('train', 'val'):
        raise ValueError('Synthetic split must be train or val.')
    source_kind = config['synthetic'].get('source', 'task_train')
    if source_kind not in ('task_train', 'div2k_train'):
        raise ValueError('synthetic.source must be task_train or div2k_train.')
    if source_kind == 'task_train':
        return [row for row in assignment_rows if row['split'] == split]
    if split != 'train':
        raise ValueError('DIV2K generation only supports --split train.')

    paths = sorted(resolve(config['dataset']['external_hq_dir']).glob('*.png'))
    if len(paths) != config['dataset']['external_count'] or not paths:
        raise ValueError('External HQ count differs from dataset.external_count.')

    forbidden = {sha256(row['hq_path']) for row in assignment_rows}
    sources = []
    for path in paths:
        if len(path.stem) != 4 or not path.stem.isdigit() or not 1 <= int(path.stem) <= 800:
            raise ValueError('Only DIV2K train IDs 0001..0800 are allowed.')
        if sha256(path) in forbidden:
            raise ValueError('External HQ overlaps with task training or validation.')
        sources.append({'image_id': path.stem, 'hq_path': str(path), 'cluster_id': -1})
    return sources


def build_settings(config, assignments, kernel_path, sources, split='train'):
    """Record inputs and generation settings for reproducibility."""
    cfg = config['synthetic']
    settings = {
        'source_split': split,
        'format': 'classifier_synthetic_v1', 'assignments_sha256': sha256(assignments),
        'kernels_path': str(kernel_path), 'kernels_sha256': sha256(kernel_path),
        'scores_sha256': sha256(kernel_path.with_name('scores.json')),
        'hq_sha256': {row['image_id']: sha256(row['hq_path']) for row in sources},
        'seed': cfg['seed'], 'sigma_min': cfg['sigma_min'], 'sigma_max': cfg['sigma_max'],
        'boundary': 'reflect', 'operation': 'convolution', 'clip': [0, 1],
        'storage': 'RGB uint8 PNG, round half up', 'exclude_original_class': True,
    }
    if cfg.get('source') == 'div2k_train':
        settings.update(
            source='div2k_train', format='deblur_synthetic_v1',
            exclude_original_class=False,
        )
    return settings


def verify_existing_manifest(folder, settings, sources):
    """Reuse complete output only when its settings and image hashes match."""
    manifest_path = folder / 'manifest.json'
    if not manifest_path.exists():
        return None

    saved = json.loads(manifest_path.read_text())
    # Older manifests were train-only. Keep them reusable without rewriting
    # their provenance (existing checkpoints record the manifest hash).
    saved_settings = dict(saved['settings'])
    saved_settings.setdefault('source_split', 'train')
    if saved_settings != settings:
        raise ValueError('Existing synthetic settings differ. Choose a new --output-dir.')

    expected = {
        (row['image_id'], cluster)
        for row in sources for cluster in range(5)
        if cluster != row['cluster_id']
    }
    found = {(row['image_id'], row['cluster_id']) for row in saved['images']}
    if found != expected or len(saved['images']) != len(expected):
        raise ValueError('Incomplete synthetic manifest.')
    for row in saved['images']:
        if row.get('split') != settings['source_split']:
            raise ValueError('Synthetic image split differs from the requested split.')
        if sha256(folder / row['lq_path']) != row['lq_sha256']:
            raise ValueError('A saved synthetic image changed.')

    print(f'Verified existing synthetic data: {len(saved["images"])} images, {manifest_path}', flush=True)
    return saved


def generate_image(hq, source, cluster, kernel, folder, settings):
    """Generate and save one deterministic HQ/kernel/noise combination."""
    seed_text = f'{settings["seed"]}:{source["image_id"]}:{cluster}'
    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    sigma = float(rng.uniform(settings['sigma_min'], settings['sigma_max']))
    blurred = blur_rgb(hq, kernel.astype(np.float32))
    lq = np.clip(blurred + rng.normal(0, sigma, hq.shape), 0, 1)
    png = np.floor(lq * 255 + 0.5).astype(np.uint8)

    relative = f'LQ/{source["image_id"]}_k{cluster}.png'
    destination = folder / relative
    if destination.exists():
        if not np.array_equal(read_rgb(destination), png):
            raise ValueError(f'Existing output differs: {destination}')
    else:
        temporary = destination.with_suffix('.tmp')
        Image.fromarray(png).save(temporary, format='PNG')
        temporary.replace(destination)

    return {
        'image_id': source['image_id'], 'cluster_id': cluster,
        'original_cluster_id': source['cluster_id'], 'hq_path': source['hq_path'],
        'hq_sha256': settings['hq_sha256'][source['image_id']],
        'lq_path': relative, 'lq_sha256': sha256(destination),
        'sigma': sigma, 'seed': seed, 'split': settings['source_split'],
    }


def generate_images(sources, kernels, folder, settings):
    """Apply each eligible kernel, loading each HQ image only once."""
    external = settings.get('source') == 'div2k_train'
    total = len(sources) * (5 if external else 4)
    images = []
    for source in sources:
        hq = read_rgb(source['hq_path']).astype(np.float32) / 255
        for cluster in range(5):
            if cluster == source['cluster_id']:
                continue
            images.append(generate_image(hq, source, cluster, kernels[cluster], folder, settings))
        print(f'Synthetic [{len(images)}/{total}]: HQ {source["image_id"]}', flush=True)
    return images


def generate(config, kernels_path=None, output_dir=None, split='train'):
    if split not in ('train', 'val'):
        raise ValueError('Synthetic split must be train or val.')
    if split == 'val':
        if config['synthetic'].get('source', 'task_train') != 'task_train':
            raise ValueError('DIV2K generation only supports --split train.')
        if not output_dir:
            raise ValueError('--split val requires a separate --output-dir.')
        if resolve(output_dir).resolve() == resolve(config['dataset']['synthetic_dir']).resolve():
            raise ValueError('Validation output must differ from dataset.synthetic_dir used for training.')
    assignments = resolve(config['dataset']['assignments'])
    assignment_rows = read_assignments(assignments)
    kernel_path = resolve(kernels_path or config['synthetic']['kernels'])
    kernels, _ = load_kernel_pool(kernel_path, assignments)

    cfg = config['synthetic']
    if not 0 <= cfg['sigma_min'] <= cfg['sigma_max']:
        raise ValueError('Invalid noise sigma range.')
    sources = load_sources(config, assignment_rows, split)
    settings = build_settings(config, assignments, kernel_path, sources, split)

    folder = resolve(output_dir or config['dataset']['synthetic_dir'])
    saved = verify_existing_manifest(folder, settings, sources)
    if saved is not None:
        return saved

    (folder / 'LQ').mkdir(parents=True, exist_ok=True)
    images = generate_images(sources, kernels.numpy(), folder, settings)
    original_count = 0 if cfg.get('source') == 'div2k_train' else len(sources)
    manifest = {
        'settings': settings, 'original_count': original_count,
        'synthetic_count': len(images),
        'total_train_count': original_count + len(images) if split == 'train' else 0,
        'images': images,
    }
    if split == 'val':
        manifest['total_val_count'] = original_count + len(images)
    manifest_path = folder / 'manifest.json'
    save_json(manifest_path, manifest)
    print(f'Saved: {manifest_path}', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description='Generate full-resolution task or external DIV2K synthetic pairs.')
    parser.add_argument('--config', default='config/classifier/synthetic.yaml')
    parser.add_argument('--kernels', help='kernels.npy with matching scores.json alongside it')
    parser.add_argument('--output-dir', help='Override dataset.synthetic_dir')
    parser.add_argument('--split', choices=('train', 'val'), default='train',
                        help='Task HQ split to generate; val requires a separate --output-dir.')
    args = parser.parse_args()
    try:
        config = load_config(resolve(args.config))
        generate(config, args.kernels, args.output_dir, split=args.split)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
