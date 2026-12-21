import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.signal import fftconvolve

from datasets.classifier_datasets import read_rgb
from kernel_estimation.kernel_ops import load_kernel_pool
from utils.utils_config import load_config
from utils.utils_dataset_records import include_combination, read_assignments
from utils.utils_io import resolve, save_json, sha256

KERNEL_BANKS = {
    'full_ls': 'results/kernel_estimation/kernels/ls_full_41x41_gamma1/kernels.npy',
    'full_nnls': 'results/kernel_estimation/kernels/nnls_full_41x41_gamma1_replicate/kernels.npy',
}


def blur_rgb(image, kernel, boundary="reflect"):
    radius = kernel.shape[0] // 2
    mode = {'reflect': 'reflect', 'replicate': 'edge'}[boundary]
    padded = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode=mode)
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

    dataset = config['dataset']
    paths = sorted(resolve(dataset['external_hq_dir']).glob('*.png'))
    if holdout_path := dataset.get('div2k_validation_manifest'):
        holdout = json.loads(resolve(holdout_path).read_text())
        if holdout['settings'].get('source_split') != 'div2k_validation':
            raise ValueError('Expected the external DIV2K validation manifest.')
        held_out = {Path(row['hq_path']).resolve() for row in holdout['images']}
        if not held_out or not held_out <= {path.resolve() for path in paths}:
            raise ValueError('DIV2K validation HQs must come from the configured training HQ directory.')
        paths = [path for path in paths if path.resolve() not in held_out]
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
    rotations = cfg.get('rotations', [0])
    if (
        not isinstance(rotations, list)
        or any(type(angle) is not int for angle in rotations)
        or rotations not in ([0], [0, 90, 180, 270])
    ):
        raise ValueError('synthetic.rotations must be [0] or [0, 90, 180, 270] (counterclockwise).')
    exclude_original = cfg.get('exclude_original_class', cfg.get('source') != 'div2k_train')
    if type(exclude_original) is not bool:
        raise ValueError('synthetic.exclude_original_class must be true or false.')
    if cfg.get('source') == 'div2k_train' and exclude_original:
        raise ValueError('DIV2K has no original kernel class to exclude.')
    boundary = cfg.get('boundary', 'reflect')
    if boundary not in ('reflect', 'replicate'):
        raise ValueError('synthetic.boundary must be reflect or replicate.')
    settings = {
        'source_split': split,
        'format': 'classifier_synthetic_v1',
        'assignments_sha256': sha256(assignments),
        'kernels_path': str(kernel_path),
        'kernels_sha256': sha256(kernel_path),
        'scores_sha256': sha256(kernel_path.with_name('scores.json')),
        'hq_sha256': {row['image_id']: sha256(row['hq_path']) for row in sources},
        'seed': cfg['seed'],
        'sigma_min': cfg['sigma_min'],
        'sigma_max': cfg['sigma_max'],
        'boundary': boundary,
        'operation': 'convolution',
        'clip': [0, 1],
        'storage': 'RGB uint8 PNG, round half up',
        'exclude_original_class': exclude_original,
    }
    if cfg.get('source') == 'div2k_train':
        settings.update(
            source='div2k_train',
            format='deblur_synthetic_v1',
            exclude_original_class=False,
        )
        if holdout_path := config['dataset'].get('div2k_validation_manifest'):
            settings['validation_manifest_sha256'] = sha256(resolve(holdout_path))

    if rotations != [0]:
        settings.update(
            format='kernel_synthetic_c4_v1',
            rotations=rotations,
            transformation='kernel_only_counterclockwise; HQ unchanged',
            label_encoding='4 * cluster_id + rotation_id',
        )
        if cfg.get('source') != 'div2k_train':
            identity = cfg.get('exclude_original_identity', True)
            if split == 'val':
                identity = cfg.get('validation_exclude_original_identity', identity)
            settings['exclude_original_identity'] = identity
            if type(settings['exclude_original_identity']) is not bool:
                raise ValueError('synthetic.exclude_original_identity must be a boolean.')
    manifest_only = (
        config['dataset'].get('synthetic_manifest_only', False)
        if split == 'train'
        else split == 'val' and cfg.get('validation_manifest_only', False)
    )
    if manifest_only:
        if rotations != [0, 90, 180, 270]:
            raise ValueError('Manifest-only generation requires four kernel rotations.')
        settings['storage'] = 'manifest_only'
    return settings


def expected_combinations(settings, sources):
    rotations = settings.get('rotations', [0])
    return {
        (row['image_id'], cluster, angle // 90)
        for row in sources
        for cluster in range(5)
        for angle in rotations
        if include_combination(settings, row, cluster, angle // 90)
    }


def verify_existing_manifest(folder, settings, sources):
    """Reuse complete output only when its settings and image hashes match."""
    manifest_path = folder / 'manifest.json'
    if not manifest_path.exists():
        return None

    saved = json.loads(manifest_path.read_text())
    saved_settings = dict(saved['settings'])
    saved_settings.setdefault('source_split', 'train')
    if saved_settings != settings:
        raise ValueError('Existing synthetic settings differ. Choose a new --output-dir.')

    expected = expected_combinations(settings, sources)
    found = {(row['image_id'], row['cluster_id'], row.get('rotation_id', 0)) for row in saved['images']}
    if found != expected or len(saved['images']) != len(expected):
        raise ValueError('Incomplete synthetic manifest.')
    source_by_id = {row['image_id']: row for row in sources}
    paths = set()
    for row in saved['images']:
        if row.get('split') != settings['source_split']:
            raise ValueError('Synthetic image split differs from the requested split.')
        source = source_by_id[row['image_id']]
        if (
            row['hq_sha256'] != settings['hq_sha256'][row['image_id']]
            or resolve(row['hq_path']).resolve() != resolve(source['hq_path']).resolve()
        ):
            raise ValueError('Synthetic HQ reference differs from its source.')
        if settings.get('rotations') and (
            type(row.get('rotation_id')) is not int or row['rotation_id'] not in range(4)
        ):
            raise ValueError('C4 records require an integer rotation_id in 0..3.')
        suffix = f'_r{row["rotation_id"] * 90}' if settings.get('rotations') else ''
        expected_path = f'LQ/{row["image_id"]}_k{row["cluster_id"]}{suffix}.png'
        if row['lq_path'] != expected_path:
            raise ValueError('Synthetic filename does not match its kernel and rotation.')
        path = (folder / row['lq_path']).resolve()
        if not path.is_relative_to(folder.resolve()) or path in paths:
            raise ValueError('Invalid or duplicate synthetic output path.')
        paths.add(path)
        if settings['storage'] == 'manifest_only':
            if path.exists() or 'lq_sha256' in row:
                raise ValueError('A manifest-only record must have no saved LQ PNG.')
        elif sha256(path) != row['lq_sha256']:
            raise ValueError('A saved synthetic image changed.')

    print(f'Verified existing synthetic data: {len(saved["images"])} images, {manifest_path}', flush=True)
    return saved


def generate_image(hq, source, cluster, kernel, folder, settings, rotation_id=0):
    """Generate and save one deterministic HQ/kernel/noise combination."""
    seed_text = f'{settings["seed"]}:{source["image_id"]}:{cluster}'
    if rotation_id:
        seed_text += f':rotation:{rotation_id}'
    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    sigma = float(rng.uniform(settings['sigma_min'], settings['sigma_max']))
    suffix = f'_r{rotation_id * 90}' if settings.get('rotations') else ''
    relative = f'LQ/{source["image_id"]}_k{cluster}{suffix}.png'
    record = {
        'image_id': source['image_id'],
        'cluster_id': cluster,
        'original_cluster_id': source['cluster_id'],
        'hq_path': source['hq_path'],
        'hq_sha256': settings['hq_sha256'][source['image_id']],
        'lq_path': relative,
    }
    if settings['storage'] != 'manifest_only':
        record['lq_sha256'] = save_blurred_png(
            hq, kernel, folder / relative, settings, rotation_id, rng, sigma
        )
    record.update(sigma=sigma, seed=seed, split=settings['source_split'])
    if settings.get('rotations'):
        record['rotation_id'] = rotation_id
    return record


def save_blurred_png(hq, kernel, destination, settings, rotation_id, rng, sigma):
    kernel = np.ascontiguousarray(np.rot90(kernel, rotation_id), dtype=np.float32)
    blurred = blur_rgb(hq, kernel, settings['boundary'])
    lq = np.clip(blurred + rng.normal(0, sigma, hq.shape), 0, 1)
    png = np.floor(lq * 255 + 0.5).astype(np.uint8)

    if destination.exists():
        if not np.array_equal(read_rgb(destination), png):
            raise ValueError(f'Existing output differs: {destination}')
    else:
        temporary = destination.with_suffix('.tmp')
        Image.fromarray(png).save(temporary, format='PNG')
        temporary.replace(destination)

    return sha256(destination)


def generate_images(sources, kernels, folder, settings, workers=8):
    """Apply each eligible kernel, loading each HQ image only once."""
    total = len(expected_combinations(settings, sources))

    def generate_source(source):
        hq = (
            None
            if settings['storage'] == 'manifest_only'
            else read_rgb(source['hq_path']).astype(np.float32) / 255
        )
        records = []
        for cluster in range(5):
            for angle in settings.get('rotations', [0]):
                if not include_combination(settings, source, cluster, angle // 90):
                    continue
                records.append(
                    generate_image(hq, source, cluster, kernels[cluster], folder, settings, angle // 90)
                )
        return records

    images = []
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        for source, records in zip(sources, executor.map(generate_source, sources)):
            images.extend(records)
            print(f'Synthetic [{len(images)}/{total}]: HQ {source["image_id"]}', flush=True)
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return images


def generate(config, kernels_path=None, output_dir=None, split='train', workers=8):
    if type(workers) is not int or workers < 1:
        raise ValueError('workers must be a positive integer.')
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
    print(
        f'Kernel rotations (CCW): {settings.get("rotations", [0])}; '
        f'exclude original class: {settings["exclude_original_class"]}; '
        f'synthetic pairs: {len(expected_combinations(settings, sources))}',
        flush=True,
    )

    folder = resolve(output_dir or config['dataset']['synthetic_dir'])
    manifest_only = settings['storage'] == 'manifest_only'
    if manifest_only and any((folder / 'LQ').glob('*.png')):
        raise ValueError('Choose a new output directory for manifest-only generation.')
    saved = verify_existing_manifest(folder, settings, sources)
    if saved is not None:
        return saved

    expected_paths = {
        f'{image_id}_k{cluster}' + (f'_r{rotation * 90}' if settings.get('rotations') else '') + '.png'
        for image_id, cluster, rotation in expected_combinations(settings, sources)
    }
    unexpected = {path.name for path in (folder / 'LQ').glob('*.png')} - expected_paths
    if unexpected:
        raise ValueError(
            'Output contains images from a different generation recipe. Use an empty output directory.'
        )

    if manifest_only:
        folder.mkdir(parents=True, exist_ok=True)
        print('Writing the training manifest without synthetic LQ PNGs.', flush=True)
    else:
        (folder / 'LQ').mkdir(parents=True, exist_ok=True)
        print(f'CPU FFT convolution + PNG encoding; parallel HQ workers={workers}', flush=True)
    images = generate_images(sources, kernels.numpy(), folder, settings, workers)
    original_count = 0 if cfg.get('source') == 'div2k_train' else len(sources)
    manifest = {
        'settings': settings,
        'original_count': original_count,
        'synthetic_count': len(images),
        'total_train_count': original_count + len(images) if split == 'train' else 0,
        'images': images,
    }
    if split == 'val':
        manifest['total_val_count'] = original_count + len(images)
    if settings.get('rotations'):
        manifest = {
            'settings': settings,
            'source_count': len(sources),
            'synthetic_count': len(images),
            'images': images,
        }

    manifest_path = folder / 'manifest.json'
    save_json(manifest_path, manifest)
    print(f'Saved: {manifest_path}', flush=True)
    return manifest


def generate_div2k_validation(config, output_dir, workers):
    """Generate a balanced DIV2K validation pool from held-out training images."""
    if not output_dir or workers < 1:
        raise ValueError('DIV2K validation needs a dedicated output directory and at least one worker.')
    source_root = resolve('data/DIV2K/GIST_style_HQ/train')
    paths = sorted(
        path for path in source_root.glob('*.png') if path.stem.isdecimal() and 1 <= int(path.stem) <= 800
    )
    if len(paths) != 800:
        raise ValueError('Expected all 800 GIST-sized DIV2K train HQs.')
    synthetic = config['synthetic']
    sampler = random.Random(synthetic['seed'])
    # Preserve the two sampling draws used to select the original 50 held-out HQs.
    reference = sampler.sample(paths, 20)
    chosen = sorted(reference + sampler.sample(sorted(set(paths) - set(reference)), 30))
    assignments = resolve(config['dataset']['assignments'])
    task_hq = {sha256(row['hq_path']) for row in read_assignments(assignments)}
    if any(sha256(path) in task_hq for path in chosen):
        raise ValueError('DIV2K validation HQ overlaps with a task HQ.')
    sources = [
        {'image_id': f'div2k_{path.stem}', 'hq_path': str(path.resolve()), 'cluster_id': -1}
        for path in chosen
    ]
    recipe = {
        **config,
        'synthetic': {
            **synthetic,
            'source': 'div2k_train',
            'exclude_original_class': False,
            'rotations': [0, 90, 180, 270],
        },
    }
    kernel_path = resolve(KERNEL_BANKS['full_nnls'])
    kernels, _ = load_kernel_pool(kernel_path, assignments)
    settings = build_settings(recipe, assignments, kernel_path, sources, split='div2k_validation')
    settings['hq_pool'] = 'DIV2K train, existing GIST-size HQs'
    settings['reference_hq_ids'] = sorted(f'div2k_{path.stem}' for path in reference)
    folder = resolve(output_dir)
    if verify_existing_manifest(folder, settings, sources):
        return

    (folder / 'LQ').mkdir(parents=True, exist_ok=True)
    images = generate_images(sources, kernels.numpy(), folder, settings, workers)
    save_json(
        folder / 'manifest.json',
        {
            'settings': settings,
            'source_count': len(sources),
            'synthetic_count': len(images),
            'images': images,
        },
    )


def main():
    parser = argparse.ArgumentParser(
        description='Generate full-resolution task or external DIV2K synthetic pairs.'
    )
    parser.add_argument('--config', default='config/classifier/synthetic_resnet18.yaml')
    parser.add_argument(
        '--div2k-validation', action='store_true', help='Generate the fixed external DIV2K validation pool.'
    )
    kernels = parser.add_mutually_exclusive_group()
    kernels.add_argument('--kernels', help='kernels.npy with matching scores.json alongside it')
    kernels.add_argument(
        '--kernel-bank',
        choices=KERNEL_BANKS,
        help='Use a named Full LS or Full NNLS bank from kernel estimation.',
    )
    parser.add_argument('--output-dir', help='Override dataset.synthetic_dir')
    parser.add_argument(
        '--workers',
        type=int,
        default=8,
        help='Parallel CPU HQ-image workers (default: 8); no change to pixels or noise seeds.',
    )
    parser.add_argument(
        '--split',
        choices=('train', 'val'),
        default='train',
        help='Task HQ split to generate; val requires a separate --output-dir.',
    )
    args = parser.parse_args()

    try:
        config = load_config(resolve(args.config))
        if args.div2k_validation:
            if args.kernels or args.kernel_bank:
                raise ValueError('DIV2K validation uses the canonical Full NNLS kernel bank.')
            generate_div2k_validation(config, args.output_dir, args.workers)
            return
        if args.kernel_bank:
            kernel_path = KERNEL_BANKS[args.kernel_bank]
            configured = config.get('synthetic', {}).get('kernels')
            if not args.output_dir and (not configured or resolve(configured) != resolve(kernel_path)):
                raise ValueError(
                    '--kernel-bank requires matching synthetic.kernels in the recipe or a separate --output-dir.'
                )
            config['synthetic']['kernels'] = kernel_path

        generate(config, args.kernels, args.output_dir, split=args.split, workers=args.workers)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
