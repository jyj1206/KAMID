import csv
import json
from pathlib import Path

from .utils_config import uses_online_photometric
from .utils_io import resolve, sha256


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
            path = resolve(row[key])
            # Archived CSVs use absolute paths. Keep the file intact for checkpoint hash checks.
            if not path.exists() and 'GIST_Public_Data' in path.parts:
                relative = path.parts[path.parts.index('GIST_Public_Data') :]
                path = resolve(Path('data', *relative))
            row[key] = str(path.resolve())
        if not Path(row['lq_path']).is_file():
            raise FileNotFoundError(row['lq_path'])

    for split in ('train', 'val'):
        if {r['cluster_id'] for r in rows if r['split'] == split} != set(range(5)):
            raise ValueError(f'{split} must contain every class.')
    return rows


def rotation_count(config):
    count = config['dataset'].get('rotation_count', 1)
    if type(count) is not int or count not in (1, 4):
        raise ValueError('dataset.rotation_count must be 1 or 4.')
    return count


def encode_kernel_record(row, count):
    if count == 1:
        return row
    base = row.get('kernel_id', row['cluster_id'])
    rotation = row.get('rotation_id', 0)
    if type(rotation) is not int or rotation not in range(count):
        raise ValueError('Invalid C4 rotation_id.')
    return {**row, 'kernel_id': base, 'rotation_id': rotation, 'cluster_id': 4 * base + rotation}


def check_manifest_rotations(config, settings):
    angles = settings.get('rotations', [0])
    if angles != ([0, 90, 180, 270] if rotation_count(config) == 4 else [0]):
        raise ValueError('Synthetic rotation settings differ from dataset.rotation_count.')


def build_c4_validation_records(config):
    folder = config['dataset'].get('c4_validation_dir')
    if not folder:
        return [], {}
    if rotation_count(config) != 4:
        raise ValueError('C4 validation requires dataset.rotation_count: 4.')
    originals = [r for r in read_assignments(config['dataset']['assignments']) if r['split'] == 'val']
    records, settings, digest = read_synthetic_records(config, originals, folder, split='val')
    provenance = {'c4_validation_manifest_sha256': digest, 'c4_validation_settings': settings}

    if settings.get('exclude_original_identity', False):
        real = [
            encode_kernel_record(
                {
                    **row,
                    'source': 'original',
                    'hq_sha256': sha256(row['hq_path']),
                    'lq_sha256': sha256(row['lq_path']),
                },
                rotation_count(config),
            )
            for row in originals
        ]
        records = real + records
        provenance['c4_validation_protocol'] = 'synthetic_without_identity_plus_real_v1'
    return records, provenance


def include_combination(settings, source, kernel_id, rotation_id):
    original = source.get('original_cluster_id', source.get('kernel_id', source['cluster_id']))
    if settings.get('exclude_original_class', True) and kernel_id == original:
        return False
    if settings.get('exclude_original_identity', False) and kernel_id == original and rotation_id == 0:
        return False
    return True


def read_synthetic_records(
    config,
    originals,
    folder,
    split='train',
    *,
    replace_original_identity=False,
    allow_manifest_only=False,
    verify_saved_lq=True,
):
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
    synthetic_config = config.get('synthetic', {})
    configured_kernels = synthetic_config.get('kernels')
    if split == 'val':
        configured_kernels = synthetic_config.get('validation_kernels', configured_kernels)
    if configured_kernels and manifest['settings']['kernels_sha256'] != sha256(resolve(configured_kernels)):
        raise ValueError(
            'Synthetic data uses a different kernel pool. Regenerate with the configured kernels.'
        )
    settings = manifest['settings']
    manifest_only = settings.get('storage') == 'manifest_only'
    if manifest_only and not allow_manifest_only:
        raise ValueError('A manifest-only pool can only be used for online deblur training.')
    if split == 'train' and allow_manifest_only and not manifest_only:
        raise ValueError('dataset.synthetic_manifest_only requires a manifest-only training pool.')
    identity_policy = config.get('synthetic', {}).get('exclude_original_identity')
    if split == 'val':
        identity_policy = config.get('synthetic', {}).get(
            'validation_exclude_original_identity', identity_policy
        )
    if identity_policy is not None and settings.get('exclude_original_identity', False) != identity_policy:
        raise ValueError('Synthetic identity exclusion settings differ; regenerate or migrate this pool.')
    train_boundary = config.get('synthetic', {}).get('boundary')
    if split == 'train' and train_boundary is not None and settings['boundary'] != train_boundary:
        raise ValueError('Training synthetic boundary does not match synthetic.boundary.')
    check_manifest_rotations(config, settings)
    if replace_original_identity and settings.get('exclude_original_class', True):
        raise ValueError('Replacing the aligned synthetic pair requires a pool with all kernel classes.')
    expected = {
        (r['image_id'], c, angle // 90): r
        for r in originals
        for c in range(5)
        for angle in settings.get('rotations', [0])
        if include_combination(settings, r, c, angle // 90)
    }
    actual, records = set(), []
    hq_hashes = {row['hq_path']: sha256(row['hq_path']) for row in originals}
    for record in manifest['images']:
        if record.get('split') != split:
            raise ValueError(f'Synthetic records must belong to {split}.')
        key = (record['image_id'], record['cluster_id'], record.get('rotation_id', 0))
        if key not in expected or key in actual:
            raise ValueError('Unexpected/duplicate synthetic image, or validation leakage.')
        actual.add(key)
        source = expected[key]
        if record['hq_sha256'] != hq_hashes[source['hq_path']]:
            raise ValueError('HQ source changed since synthetic generation.')
        lq = (folder / record['lq_path']).resolve()
        if not lq.is_relative_to(folder.resolve()):
            raise ValueError('Invalid or changed synthetic image.')
        if manifest_only:
            expected_path = f'LQ/{key[0]}_k{key[1]}_r{key[2] * 90}.png'
            if record['lq_path'] != expected_path or 'lq_sha256' in record:
                raise ValueError('Invalid manifest-only synthetic record.')
        elif (split != 'train' or verify_saved_lq) and sha256(lq) != record['lq_sha256']:
            raise ValueError('Invalid or changed synthetic image.')
        if (
            replace_original_identity
            and key[2] == 0
            and key[1] == source.get('kernel_id', source['cluster_id'])
        ):
            continue
        merged = {**source, **record, 'lq_path': str(lq), 'hq_path': source['hq_path'], 'source': 'synthetic'}
        merged.pop('kernel_id', None)
        if manifest_only:
            merged.pop('lq_sha256', None)
        if rotation_count(config) == 4:
            merged['image_id'] = lq.stem
        records.append(encode_kernel_record(merged, rotation_count(config)))

    if actual != set(expected):
        raise ValueError(
            'Synthetic manifest must contain exactly four alternate kernels per source image (legacy), or exactly the configured C4 combinations after identity exclusion.'
        )
    return records, manifest['settings'], sha256(path)


def read_div2k_records(config, originals, kernel_hash, assignments_hash, *, online_photometric=False):
    folder = resolve(config['dataset']['div2k_synthetic_dir']).resolve()
    manifest_path = folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    settings = manifest['settings']
    check_manifest_rotations(config, settings)
    if settings.get('source_split', 'train') != 'train':
        raise ValueError('External synthetic data must be training-only.')
    if settings.get('source') != 'div2k_train' or settings['kernels_sha256'] != kernel_hash:
        raise ValueError('Expected external DIV2K train images with the same kernel pool.')
    if settings['assignments_sha256'] != assignments_hash:
        raise ValueError('External synthetic data uses a different split or class indexing.')
    forbidden = {sha256(path) for path in {row['hq_path'] for row in originals}}
    manifest_only = settings.get('storage') == 'manifest_only'
    if manifest_only != online_photometric:
        raise ValueError('Manifest-only DIV2K requires always-on photometric training.')
    held_out_ids = set()
    if manifest_only:
        validation_path = resolve(config['dataset']['div2k_validation_manifest'])
        validation = json.loads(validation_path.read_text())
        if validation['settings'].get('source_split') != 'div2k_validation' or settings.get(
            'validation_manifest_sha256'
        ) != sha256(validation_path):
            raise ValueError('DIV2K training manifest was built with a different validation split.')
        held_out_ids = {Path(row['hq_path']).stem for row in validation['images']}
        forbidden.update(row['hq_sha256'] for row in validation['images'])
        synthetic = config['synthetic']
        if any(settings[key] != synthetic[key] for key in ('boundary', 'sigma_min', 'sigma_max')):
            raise ValueError('External DIV2K and task data must use the same online blur and noise settings.')
    pairs, records, source_hashes = set(), [], {}
    for row in manifest['images']:
        if row.get('split') != 'train':
            raise ValueError('External synthetic records must be training-only.')
        image_id, cluster = row['image_id'], row['cluster_id']
        rotation = row.get('rotation_id', 0)
        if len(image_id) != 4 or not image_id.isdigit() or not 1 <= int(image_id) <= 800:
            raise ValueError('External source must be DIV2K train (0001..0800).')
        if image_id in held_out_ids:
            raise ValueError('External training data includes a DIV2K validation HQ.')
        if (
            type(cluster) is not int
            or cluster not in range(5)
            or type(rotation) is not int
            or rotation not in range(rotation_count(config))
            or (image_id, cluster, rotation) in pairs
        ):
            raise ValueError('Invalid or duplicate external synthetic record.')
        pairs.add((image_id, cluster, rotation))
        hq = resolve(row['hq_path']).resolve()
        if str(hq) not in source_hashes:
            source_hashes[str(hq)] = sha256(hq)
        if source_hashes[str(hq)] != row['hq_sha256'] or row['hq_sha256'] in forbidden:
            raise ValueError('External HQ changed or overlaps with the task data.')
        lq = (folder / row['lq_path']).resolve()
        if not lq.is_relative_to(folder):
            raise ValueError('External synthetic image path escapes the manifest directory.')
        if manifest_only:
            expected = f'LQ/{image_id}_k{cluster}_r{rotation * 90}.png'
            if (
                row['lq_path'] != expected
                or 'lq_sha256' in row
                or hq.stem != image_id
                or settings['hq_sha256'].get(image_id) != row['hq_sha256']
            ):
                raise ValueError('Invalid online DIV2K record.')
        elif sha256(lq) != row['lq_sha256']:
            raise ValueError('External synthetic image changed.')
        merged = {**row, 'hq_path': str(hq), 'lq_path': str(lq), 'source': 'div2k'}
        if rotation_count(config) == 4:
            merged['image_id'] = lq.stem
        records.append(encode_kernel_record(merged, rotation_count(config)))
    source_ids = {image_id for image_id, _, _ in pairs}
    if pairs != {
        (image_id, cluster, rotation)
        for image_id in source_ids
        for cluster in range(5)
        for rotation in range(rotation_count(config))
    }:
        raise ValueError('Every external image must have all five kernel classes.')
    if len(source_ids) != config['dataset']['div2k_count']:
        raise ValueError('External image count differs from dataset.div2k_count.')
    return records, settings, sha256(manifest_path)


def build_records(config, mode, *, legacy_c4_mix=False, allow_manifest_only=False, verify_saved_lq=True):
    assignments = resolve(config['dataset']['assignments'])
    rows = read_assignments(assignments)
    for row in rows:
        row['lq_sha256'] = sha256(row['lq_path'])
        row['source'] = 'original'
    train = [dict(r) for r in rows if r['split'] == 'train']
    val = [dict(r) for r in rows if r['split'] == 'val']
    count = rotation_count(config)
    mixed = mode == 'original_plus_synthetic'
    replace_original_identity = mixed and count == 4 and not legacy_c4_mix
    include_aligned = config['dataset'].get('include_aligned_synthetic', False)
    if type(include_aligned) is not bool or (include_aligned and not replace_original_identity):
        raise ValueError('include_aligned_synthetic requires a new C4 mixed training run.')
    provenance = {'assignments_sha256': sha256(assignments)}
    if mixed:
        synthetic, settings, digest = read_synthetic_records(
            config,
            train,
            config['dataset']['synthetic_dir'],
            replace_original_identity=replace_original_identity and not include_aligned,
            allow_manifest_only=allow_manifest_only,
            verify_saved_lq=verify_saved_lq,
        )
        if replace_original_identity:
            provenance['c4_training_mix'] = (
                'original_plus_all_synthetic' if include_aligned else 'original_replaces_aligned_synthetic'
            )
        train.extend(synthetic)
        provenance['synthetic_manifest_sha256'] = digest
        provenance['synthetic_settings'] = settings

    if count == 4:
        expanded = []
        for row in train:
            if row['source'] == 'original' and replace_original_identity:
                expanded.append(encode_kernel_record(row, count))
            elif row['source'] == 'original':
                for rotation in range(4):
                    expanded.append(
                        encode_kernel_record(
                            {
                                **row,
                                'rotation_id': rotation,
                                'image_rotation_id': rotation,
                                'image_id': row['image_id'] + f'_r{rotation * 90}',
                            },
                            4,
                        )
                    )
            else:
                expanded.append(row)

        train = expanded
        val = [encode_kernel_record(row, 4) for row in val]
    return train, val, provenance


def build_deblur_records(config, *, legacy_c4_mix=False):
    sources = config['dataset']['sources']
    training_mode = config.get('training', {}).get('mode', 'split')
    if training_mode not in ('split', 'final'):
        raise ValueError('training.mode must be split or final.')
    if training_mode != 'final' and config['dataset'].get('validation_synthetic_dir'):
        raise ValueError('validation_synthetic_dir is only allowed for final training.')

    data_mode = 'original_plus_synthetic' if 'synthetic' in sources else 'original'
    train, validation, provenance = build_records(
        config,
        data_mode,
        legacy_c4_mix=legacy_c4_mix,
        allow_manifest_only=config['dataset'].get('synthetic_manifest_only', False),
        verify_saved_lq=not (
            config['dataset'].get('synthetic_clean_cache')
            or config['dataset'].get('synthetic_online_blur')
            or uses_online_photometric(config['dataset'])
        ),
    )
    c4_mixed_training = 'c4_training_mix' in provenance

    generation_path = config.get('synthetic', {}).get('kernels') or config.get('kernel', {}).get('path')
    kernel_hash = sha256(resolve(generation_path)) if generation_path else None
    if data_mode == 'original_plus_synthetic':
        if provenance['synthetic_settings']['kernels_sha256'] != kernel_hash:
            raise ValueError('Synthetic images were generated with a different kernel pool.')

    if config['dataset'].get('synthetic_hq_reflection'):
        provenance['synthetic_hq_reflection'] = True

    hashes = {path: sha256(path) for path in {row['hq_path'] for row in train + validation}}
    for row in train + validation:
        row['hq_sha256'] = hashes[row['hq_path']]

    if 'div2k' in sources:
        external, settings, digest = read_div2k_records(
            config,
            train + validation,
            kernel_hash,
            provenance['assignments_sha256'],
            online_photometric=uses_online_photometric(config['dataset']),
        )
        train.extend(external)
        provenance['div2k_manifest_sha256'] = digest
        provenance['div2k_settings'] = settings

    if training_mode == 'final':
        if rotation_count(config) == 4 and not c4_mixed_training:
            train.extend(
                encode_kernel_record(
                    {
                        **row,
                        'rotation_id': rotation,
                        'image_rotation_id': rotation,
                        'image_id': row['image_id'] + f'_r{rotation * 90}',
                    },
                    4,
                )
                for row in validation
                for rotation in range(4)
            )
        else:
            train.extend(validation)

        if 'synthetic' in sources:
            folder = config['dataset'].get('validation_synthetic_dir')
            if not folder:
                raise ValueError('Final synthetic training requires dataset.validation_synthetic_dir.')

            online = uses_online_photometric(config['dataset']) or config['dataset'].get(
                'synthetic_online_blur', False
            )
            synthetic, settings, digest = read_synthetic_records(
                config,
                validation,
                folder,
                split='val',
                replace_original_identity=c4_mixed_training
                and not config['dataset'].get('include_aligned_synthetic'),
                allow_manifest_only=online,
            )
            if settings['kernels_sha256'] != kernel_hash:
                raise ValueError('Validation synthetic images use a different kernel pool.')
            for key in (
                'seed',
                'sigma_min',
                'sigma_max',
                'boundary',
                'operation',
                'clip',
                'storage',
                'exclude_original_class',
                'rotations',
            ):
                if key == 'storage' and online:
                    continue
                if settings.get(key) != provenance['synthetic_settings'].get(key):
                    raise ValueError(f'Train and validation synthetic settings differ: {key}')

            train.extend(synthetic)
            provenance['validation_synthetic_manifest_sha256'] = digest
            provenance['validation_synthetic_settings'] = settings

        provenance['training_mode'] = 'final'
        validation = []

    return train, validation, provenance
