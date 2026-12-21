import argparse
import json
from pathlib import Path

import torch

from datasets.single_image_datasets import SingleImageDataset
from kernel_estimation.kernel_ops import expand_kernel_rotations, load_kernel_pool
from test_classifier import predict_test_kernels
from utils.utils_baselines import BASELINES, apply_parameters, load_baseline_selection
from utils.utils_checkpoint import DEFAULT_STITCHED_CLASSIFIER, load_deblur_classifier
from utils.utils_dataset_records import rotation_count
from utils.utils_deblur import restore
from utils.utils_deblur_experiments import (
    baseline_artifact_name,
    comparison_artifact_location,
    comparison_run_dir,
    load_inference_source,
)
from utils.utils_io import (
    reserve_run_dir,
    resolve,
    run_output_dir,
    save_json,
    save_rgb,
    sha256,
)
from utils.utils_runtime import configure_runtime
from utils.utils_submission import (
    create_submission_zip,
    publish_submission_images,
    publish_submission_zip,
)
from utils.utils_transforms import get_transforms

PREVIOUS_STITCHED_CLASSIFIER = (
    'results/kernel_classifier/full_replicate_41x41_20class/resnet50/original_plus_synthetic/best_c4.pt'
)


def main():
    parser = argparse.ArgumentParser(description='Restore test PNGs and create a submission ZIP.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--weights')
    source.add_argument('--config')
    parser.add_argument('--device')
    parser.add_argument(
        '--gpu-memory-mb', type=int, help='Limit CUDA allocator memory for inference alongside training.'
    )
    parser.add_argument('--input-dir')
    parser.add_argument('--output-dir')
    parser.add_argument(
        '--tta',
        nargs='?',
        const='c4',
        choices=('c4',),
        default='none',
        help='Average predictions over four rotations.',
    )
    parser.add_argument(
        '--classifier-weights',
        help='Explicitly select another compatible classifier without changing restoration kernels.',
    )
    parser.add_argument(
        '--kernel-path', help='Explicitly select a compatible five-kernel bank for inference.'
    )
    parser.add_argument('--classifier-aggregation', choices=('stitched', 'mean_softmax'), default='stitched')
    parser.add_argument(
        '--submission-name', help='ZIP basename under submission/ (shortened to 64 characters if needed).'
    )
    parser.add_argument('--selection-file', help='Validation-selected Wiener or HQS settings')
    args = parser.parse_args()
    model, checkpoint, config, weights, initialization = load_inference_source(args.weights, args.config)
    name = config['model']['name']
    options = {**config.get('inference', {}), 'tta': args.tta}
    config['inference'] = options
    selection = options.get('selection', 'classifier')
    tta = options.get('tta', 'none')
    size_padding = options.get('size_padding', config.get('validation', {}).get('size_padding', 'zero'))
    if size_padding not in ('zero', 'replicate'):
        parser.error('Inference size padding must be zero or replicate.')
    if args.submission_name and (
        Path(args.submission_name).name != args.submission_name or not args.submission_name.endswith('.zip')
    ):
        parser.error('--submission-name must be a ZIP basename, without directories.')
    if args.selection_file and name not in BASELINES:
        parser.error('--selection-file is only for Wiener or HQS.')
    if selection != 'classifier':
        parser.error('Test inference uses predicted kernels.')
    conditioned = name in ('kamid', 'wiener', 'hqs')
    if args.classifier_weights and (not conditioned or selection != 'classifier'):
        parser.error('--classifier-weights requires a conditioned model with classifier selection.')
    use_default_stitched = (
        not args.classifier_weights
        and name == 'kamid'
        and selection == 'classifier'
        and args.classifier_aggregation == 'stitched'
        and rotation_count(config) == 4
        and resolve(config['kernel']['classifier_weights']).resolve()
        == resolve(PREVIOUS_STITCHED_CLASSIFIER).resolve()
    )
    classifier_weights = args.classifier_weights or (
        DEFAULT_STITCHED_CLASSIFIER if use_default_stitched else None
    )
    if classifier_weights:
        config['kernel']['classifier_weights'] = str(resolve(classifier_weights))
    classifier_variant = '_resnet18' if use_default_stitched else ''
    device = configure_runtime(config['runtime'], args.device)
    if args.gpu_memory_mb is not None:
        if (
            device.type != 'cuda'
            or not 0 < args.gpu_memory_mb * 1024**2 <= torch.cuda.get_device_properties(device).total_memory
        ):
            parser.error(
                '--gpu-memory-mb requires a CUDA device and a positive limit within its total memory.'
            )
        torch.cuda.set_per_process_memory_fraction(
            args.gpu_memory_mb * 1024**2 / torch.cuda.get_device_properties(device).total_memory,
            device,
        )
    input_dir = resolve(args.input_dir or config['dataset']['test_dir'])
    experiment_root = config['experiment']['output_dir'] if args.config else resolve(weights).parent
    suffix = 'test' if args.config else f'test_{resolve(weights).stem}'
    comparison = comparison_artifact_location(config, checkpoint, tta)
    if comparison and classifier_variant:
        comparison_root, comparison_stem = comparison
        comparison = comparison_root, comparison_stem + classifier_variant
    baseline = baseline_artifact_name(config, checkpoint)
    fixed_output = comparison is not None and args.output_dir is None and baseline is None

    if args.output_dir:
        output = resolve(args.output_dir)
    elif comparison:
        comparison_root, comparison_stem = comparison
        output = comparison_run_dir(comparison_root, comparison_stem, 'test')
        if baseline is not None:
            output = reserve_run_dir(output)
    else:
        output = run_output_dir(experiment_root, suffix + classifier_variant)

    publication_root = experiment_root
    submission_stem = Path(config['experiment']['output_dir']).name
    checkpoint_suffix = ''
    if checkpoint and checkpoint.get('update') is not None:
        weight_kind = checkpoint.get('model_weights') or 'step'
        checkpoint_suffix = f'_{weight_kind}{checkpoint["update"]}'
    if args.submission_name:
        submission_stem = Path(args.submission_name).stem
        checkpoint_suffix = ''
    tta_suffix = f'_tta_{tta}' if tta != 'none' else ''
    if tta_suffix:
        submission_stem = submission_stem.removesuffix(tta_suffix)
    if comparison:
        publication_root, comparison_stem = comparison
        submission_stem = Path(args.submission_name).stem if args.submission_name else comparison_stem
        checkpoint_suffix = tta_suffix = ''
    elif not args.submission_name:
        checkpoint_suffix += classifier_variant

    dataset = SingleImageDataset(input_dir, split='', lq_dir='', transform=get_transforms('test'))
    if args.kernel_path and not conditioned:
        parser.error('--kernel-path requires a conditioned model.')

    kernels = kernel_metadata = classifier_metadata = baseline_selection = predicted = None
    selections = {}
    weights_hash = sha256(weights) if weights else None
    input_hashes = {path.name: sha256(path) for path in dataset.image_paths}
    if output.exists() and any(output.iterdir()):
        if fixed_output and not (
            args.kernel_path or args.classifier_weights or args.selection_file or args.submission_name
        ):
            expected = {
                'weights_sha256': weights_hash,
                'input_sha256': input_hashes,
                'size_padding': size_padding,
                'selection': selection if conditioned else 'unconditioned',
                'classifier_aggregation': args.classifier_aggregation if conditioned else None,
                'classifier_override': bool(classifier_weights),
                'kernel_override': False,
            }
            if conditioned and selection == 'classifier':
                path = resolve(config['kernel']['classifier_weights'])
                expected['classifier'] = {'path': str(path), 'sha256': sha256(path)}
            reused = matching_submission(output, expected, options, config)
            if reused is not None:
                published, images = reused
                print(f'Submission ZIP: {published}\nSubmission images: {images}', flush=True)
                return
        raise FileExistsError(
            f'Test output already exists: {output}. Use --output-dir and --submission-name for different settings.'
        )
    if conditioned:
        if checkpoint:
            kernels, kernel_metadata = checkpoint['kernels'], checkpoint['kernel_metadata']
            classifier_metadata = checkpoint['classifier']
        else:
            kernels, kernel_metadata = load_kernel_pool(
                config['kernel']['path'], config['dataset']['assignments']
            )
            kernels = expand_kernel_rotations(kernels, rotation_count(config))

        if args.kernel_path:
            replacement, replacement_metadata = load_kernel_pool(
                args.kernel_path, config['dataset']['assignments']
            )
            replacement = expand_kernel_rotations(replacement, rotation_count(config))
            if replacement.shape != kernels.shape:
                raise ValueError(
                    'Replacement kernels must match the stored kernel bank shape and class count.'
                )
            kernels, kernel_metadata = replacement, replacement_metadata
            config['kernel']['path'] = replacement_metadata['kernels_path']

        if selection == 'classifier':
            expected_classifier = checkpoint['classifier'] if checkpoint and not classifier_weights else None
            classifier, classifier_metadata = load_deblur_classifier(config, device, expected_classifier)
            predicted = predict_test_kernels(
                classifier_metadata['path'],
                input_dir,
                device,
                model=classifier,
                expected_weights_sha256=classifier_metadata['sha256'],
                aggregation=args.classifier_aggregation,
            )
            selections = predicted['selections']
            if selections.keys() != {path.name for path in dataset.image_paths}:
                raise ValueError('Classifier predictions must cover every test image exactly once.')
            del classifier

        if args.selection_file:
            path = args.selection_file
            baseline_selection = load_baseline_selection(path, config, kernel_metadata, classifier_metadata)
            apply_parameters(model, baseline_selection['parameters'])

        kernels = kernels.to(device)

    output.mkdir(parents=True, exist_ok=not fixed_output)
    model = model.to(device).eval()
    with torch.inference_mode():
        for index in range(len(dataset)):
            image, filename = dataset[index]
            cluster = selections.get(filename)
            kernel = kernels[cluster : cluster + 1] if conditioned else None
            image = image[None].to(device)
            restored = restore(model, image, kernel, tta, size_padding=size_padding)
            if not torch.isfinite(restored).all():
                raise RuntimeError('Non-finite restored image.')
            save_rgb(output / 'images' / filename, restored)

    archive = output / 'submission.zip'
    manifest = create_submission_zip(input_dir, output / 'images', archive)
    published = publish_submission_zip(
        archive,
        publication_root,
        f'{submission_stem}.zip',
        variant_suffix=checkpoint_suffix + tta_suffix,
        fixed_name=fixed_output,
    )
    try:
        published_images = publish_submission_images(output / 'images', published)
    except OSError:
        published.unlink()
        raise
    manifest.update(
        weights_sha256=weights_hash,
        initialization=initialization,
        kernel=kernel_metadata,
        classifier=classifier_metadata,
        baseline=baseline_selection,
        input_dir=str(input_dir),
        input_sha256=input_hashes,
        classifier_predictions=predicted['output_dir'] if predicted else None,
        classifier_aggregation=predicted['aggregation'] if predicted else None,
        classifier_override=bool(classifier_weights),
        kernel_override=bool(args.kernel_path),
        training_classifier=checkpoint.get('classifier') if checkpoint else None,
        training_kernel=checkpoint.get('kernel_metadata') if checkpoint else None,
        size_padding=size_padding,
        selection=selection if conditioned else 'unconditioned',
        submission_zip=str(published),
        submission_images=str(published_images),
        inference=options,
        seed=None,
        config=config,
    )
    save_json(output / 'manifest.json', manifest)
    print(f'Submission ZIP: {published}\nSubmission images: {published_images}', flush=True)


def matching_submission(output, expected, options, config):
    try:
        manifest = json.loads((output / 'manifest.json').read_text())
        if any(manifest.get(key) != value for key, value in expected.items()):
            return None
        recorded = manifest['inference']
        default_pooling = config['model']['args'].get('pooling', 'local')
        if recorded.get('tta') != options.get('tta') or recorded.get(
            'pooling', default_pooling
        ) != options.get('pooling', default_pooling):
            return None
        published = Path(manifest['submission_zip'])
        images = Path(manifest['submission_images'])
        if sha256(published) != manifest['zip_sha256']:
            return None
        rows = manifest['images']
        if set(expected['input_sha256']) != {row['filename'] for row in rows}:
            return None
        if not all(sha256(images / row['filename']) == row['sha256'] for row in rows):
            return None
        return published, images
    except (OSError, ValueError, KeyError, TypeError):
        return None


if __name__ == '__main__':
    main()
