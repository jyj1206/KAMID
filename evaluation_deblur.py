import argparse
import fcntl
import json
import time
from contextlib import contextmanager, nullcontext
from copy import deepcopy

import torch

from datasets.paired_image_datasets import PairedImageDataset
from kernel_estimation.kernel_ops import expand_kernel_rotations, load_kernel_pool
from utils.utils_baselines import BASELINES, apply_parameters, load_baseline_selection
from utils.utils_checkpoint import load_deblur_classifier
from utils.utils_classifier_predictions import validation_kernel_predictions
from utils.utils_dataset_records import (
    build_c4_validation_records,
    build_records,
    rotation_count,
)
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
    write_csv,
)
from utils.utils_metric import metrics_from_images, restoration_summary
from utils.utils_runtime import configure_runtime
from utils.utils_transforms import get_transforms


def main():
    parser = argparse.ArgumentParser(description='Score full-resolution validation restorations.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--weights')
    source.add_argument('--config')
    parser.add_argument('--device')
    parser.add_argument('--output-dir')
    parser.add_argument(
        '--metric-output',
        choices=('png', 'float'),
        default='png',
        help='Primary PSNR/SSIM; both PNG and float values are always saved.',
    )
    parser.add_argument(
        '--tta',
        nargs='?',
        const='c4',
        choices=('c4',),
        default='none',
        help='Enable C4 rotation averaging (off by default).',
    )
    parser.add_argument(
        '--kernel-path',
        help='Explicit compatible kernel bank for evaluation; training metadata is preserved.',
    )
    parser.add_argument(
        '--validation-data-config',
        help='Explicit dataset/synthetic config for evaluating historical checkpoints on a common validation pool.',
    )
    parser.add_argument(
        '--gpu-memory-mb', type=int, help='Optional allocator limit for evaluating alongside training.'
    )
    parser.add_argument('--selection', choices=('classifier', 'oracle'))
    parser.add_argument(
        '--selection-file', help='Reuse validation-selected Wiener or HQS parameters without tuning.'
    )
    parser.add_argument(
        '--validation-padding',
        choices=('zero', 'replicate'),
        help='Override the checkpoint size matching mode for NAFNet or KAMID validation.',
    )
    parser.add_argument(
        '--validation-set',
        choices=('both', 'original', 'c4'),
        default='both',
        help='Evaluate both available sets by default. original is Val 20 and c4 is Val 400.',
    )
    args = parser.parse_args()
    inference = load_inference_source(args.weights, args.config)
    model, checkpoint, config, weights, _ = inference
    if config.get('training', {}).get('mode') == 'final':
        parser.error(
            'The 100-pair models use DIV2K validation during training. Use a split checkpoint for Val 20 or Val 400.'
        )
    options = {**config.get('inference', {}), 'tta': args.tta}
    config['inference'] = options
    validation_config = deepcopy(config)
    validation_override = None

    if args.validation_data_config:
        from utils.utils_config import load_config

        path = resolve(args.validation_data_config)
        overrides = load_config(path)
        if set(overrides) - {'dataset', 'synthetic'}:
            parser.error('Validation data overrides may contain only dataset and synthetic sections.')
        for section, values in overrides.items():
            validation_config[section] = {**validation_config.get(section, {}), **values}
        validation_override = {'path': str(path), 'sha256': sha256(path), 'settings': overrides}

    default_selection = (
        config.get('validation', {}).get('selection')
        or options.get('selection')
        or (checkpoint.get('validation_selection', 'classifier') if checkpoint else 'classifier')
    )
    selection = args.selection or default_selection
    if selection == 'none':
        selection = 'oracle'
    device = configure_runtime(config['runtime'], args.device)
    if args.gpu_memory_mb is not None:
        if args.gpu_memory_mb <= 0 or device.type != 'cuda':
            parser.error('--gpu-memory-mb requires a positive limit and CUDA.')
        total = torch.cuda.get_device_properties(device).total_memory
        fraction = args.gpu_memory_mb * 1024**2 / total
        if fraction > 1:
            parser.error('GPU memory limit exceeds device capacity.')
        torch.cuda.set_per_process_memory_fraction(fraction, device)

    name = config['model']['name']
    size_padding = args.validation_padding or config.get('validation', {}).get('size_padding', 'zero')
    if size_padding != 'zero' and name in BASELINES:
        parser.error('Validation size padding applies to NAFNet and KAMID.')
    conditioned = name in ('kamid', 'wiener', 'hqs')
    if args.selection_file and name not in BASELINES:
        parser.error('--selection-file requires Wiener or HQS.')
    if not conditioned:
        if args.selection:
            parser.error('Kernel selection only applies to conditioned models.')
        selection = 'unconditioned'

    has_c4 = bool(
        validation_config['dataset'].get('c4_validation_dir')
        or (checkpoint and checkpoint.get('c4_val_records'))
    )
    if args.validation_set == 'both':
        splits = ('original', 'c4') if has_c4 else ('original',)
        if not has_c4:
            print('Val 400 is unavailable for this checkpoint or configuration. Evaluating Val 20.')
    else:
        splits = (args.validation_set,)

    if splits == ('c4',) and not has_c4:
        parser.error('Val 400 is unavailable for this checkpoint or configuration.')

    model.to(device).eval()
    explicit_output = resolve(args.output_dir) if args.output_dir else None
    shared_output = explicit_output if len(splits) > 1 else None
    comparison = comparison_artifact_location(config, checkpoint, args.tta)
    baseline = baseline_artifact_name(config, checkpoint)

    with evaluation_lock(shared_output) if shared_output is not None else nullcontext():
        for validation_set in splits:
            split = 'validation20' if validation_set == 'original' else 'validation400'
            if shared_output is not None:
                output = shared_output / split
            elif explicit_output is not None:
                output = explicit_output
            elif comparison:
                comparison_root, stem = comparison
                output = comparison_run_dir(comparison_root, stem, split)
                if baseline is not None:
                    output = reserve_run_dir(output)
            else:
                folder = (
                    'validation'
                    if selection in ('classifier', 'unconditioned')
                    else f'validation_{selection}'
                )
                if validation_set == 'c4':
                    folder += '_c4'
                experiment = config['experiment']['output_dir'] if args.config else resolve(weights).parent
                suffix = folder if args.config else f'{folder}_{resolve(weights).stem}'
                output = run_output_dir(experiment, suffix)

            print(f'Evaluating {split} | TTA {args.tta}', flush=True)
            with evaluation_lock(output):
                if output.exists() and any(output.iterdir()):
                    if (
                        comparison
                        and baseline is None
                        and explicit_output is None
                        and not (args.kernel_path or args.validation_data_config or args.selection_file)
                    ):
                        expected = {
                            'weights_sha256': sha256(weights),
                            'validation_set': validation_set,
                            'primary_metric': args.metric_output,
                            'selection': selection if conditioned else 'unconditioned',
                            'size_padding': size_padding,
                            'validation_data_override': None,
                            'parameters_source': None,
                        }
                        if matching_validation(output, expected, options):
                            print(f'Using existing validation results: {output}', flush=True)
                            continue
                    raise FileExistsError(
                        f'Evaluation output already exists: {output}. Use --output-dir for different settings.'
                    )
                evaluate_split(
                    args,
                    inference,
                    validation_config,
                    validation_override,
                    validation_set,
                    output,
                    parser,
                    selection,
                    device,
                )


def matching_validation(output, expected, options):
    try:
        summary = json.loads((output / 'summary.json').read_text())
        if any(summary.get(key) != value for key, value in expected.items()):
            return False
        recorded_options = summary['inference']
        if any(recorded_options.get(key) != options.get(key) for key in ('tta', 'pooling')):
            return False
        if summary.get('kernel') != summary.get('training_kernel'):
            return False
        records = summary['validation_records']
        return (
            len(records) == summary['images']
            and (output / 'scores.csv').is_file()
            and all(
                sha256(row[f'{kind}_path']) == row[f'{kind}_sha256']
                for row in records
                for kind in ('hq', 'lq')
            )
            and all((output / 'images' / resolve(row['lq_path']).name).is_file() for row in records)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


@contextmanager
def evaluation_lock(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name('.' + output.name + '.evaluation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another evaluation is already writing: {output}') from error

        yield


def evaluate_split(
    args, inference, validation_config, validation_override, validation_set, output, parser, selection, device
):
    model, checkpoint, config, weights, initialization = inference
    options = config['inference']
    tta = options['tta']
    name = config['model']['name']
    conditioned = name in ('kamid', 'wiener', 'hqs')
    size_padding = args.validation_padding or config.get('validation', {}).get('size_padding', 'zero')
    data_provenance = {}

    if checkpoint:
        records = (
            checkpoint.get('c4_val_records', []) if validation_set == 'c4' else checkpoint['val_records']
        )
        if validation_set == 'c4' and validation_config['dataset'].get('c4_validation_dir'):
            records, data_provenance = build_c4_validation_records(validation_config)
        elif validation_set == 'original' and validation_override:
            original_config = deepcopy(validation_config)
            original_config['dataset'].pop('include_aligned_synthetic', None)
            _, records, data_provenance = build_records(original_config, 'original')

        if not records:
            raise ValueError('The requested validation split is not available.')
        kernels, kernel_metadata, classifier_metadata = (
            checkpoint[k] for k in ('kernels', 'kernel_metadata', 'classifier')
        )
        for row in records:
            for kind in ('hq', 'lq'):
                if sha256(row[f'{kind}_path']) != row[f'{kind}_sha256']:
                    raise ValueError('Validation data changed since training.')
    else:
        if validation_set == 'c4':
            records, data_provenance = build_c4_validation_records(validation_config)
            if not records:
                parser.error('Set dataset.c4_validation_dir to the synthetic validation folder.')
        else:
            _, records, data_provenance = build_records(validation_config, 'original')

        kernels = kernel_metadata = classifier_metadata = None
        if conditioned:
            kernels, kernel_metadata = load_kernel_pool(
                config['kernel']['path'], config['dataset']['assignments']
            )
            kernels = expand_kernel_rotations(kernels, rotation_count(config))

    training_kernel_metadata = checkpoint.get('kernel_metadata') if checkpoint else None
    if args.kernel_path:
        if not conditioned:
            parser.error('--kernel-path requires a conditioned model.')
        replacement, replacement_metadata = load_kernel_pool(
            args.kernel_path, validation_config['dataset']['assignments']
        )
        replacement = expand_kernel_rotations(replacement, rotation_count(validation_config))
        if kernels is not None and replacement.shape != kernels.shape:
            parser.error('Evaluation kernel override must preserve class count and kernel size.')
        kernels, kernel_metadata = replacement, replacement_metadata

    if conditioned and selection == 'classifier':
        classifier, classifier_metadata = load_deblur_classifier(config, device, classifier_metadata)
        selections = validation_kernel_predictions(
            classifier_metadata['path'],
            records,
            device,
            classifier,
            classifier_metadata['sha256'],
            cache_name='validation_c4' if validation_set == 'c4' else 'validation',
        )
        records = [{**row, 'selected_cluster_id': selections[row['image_id']]} for row in records]
        del classifier

    dataset = PairedImageDataset(records=records, transform=get_transforms('validation'))
    kernels = kernels.to(device) if kernels is not None else None
    parameters = config['model']['args']
    parameters_source = None

    if args.selection_file:
        selected = load_baseline_selection(args.selection_file, config, kernel_metadata, classifier_metadata)
        parameters = selected['parameters']
        apply_parameters(model, parameters)
        parameters_source = {
            'path': str(resolve(args.selection_file)),
            'sha256': sha256(resolve(args.selection_file)),
            'validation_set': selected.get('validation_set', 'original'),
        }

    output.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.perf_counter()

    with torch.inference_mode():
        for index, record in enumerate(records):
            sample = dataset[index]
            lq = sample['lq'][None].to(device)
            target = sample['hq'][None].to(device)
            baseline = metrics_from_images(lq, target)
            cluster = None
            if conditioned:
                cluster = record['cluster_id'] if selection == 'oracle' else record['selected_cluster_id']
            kernel = kernels[cluster : cluster + 1] if conditioned else None

            restored = restore(model, lq, kernel, tta, size_padding=size_padding).float()
            if not torch.isfinite(restored).all():
                raise RuntimeError('Non-finite restored image.')
            restored = restored.clamp(0, 1)
            float_metrics = metrics_from_images(restored, target)
            png_metrics = metrics_from_images(torch.floor(restored * 255 + 0.5) / 255, target)
            metrics = png_metrics if args.metric_output == 'png' else float_metrics
            rows.append(
                {
                    'image_id': record['image_id'],
                    'filename': sample['filename'],
                    'cluster_id': cluster,
                    'target_cluster_id': record['cluster_id'],
                    **metrics,
                    **{f'png_{key}': value for key, value in png_metrics.items()},
                    **{f'float_{key}': value for key, value in float_metrics.items()},
                    'input_psnr': baseline['psnr'],
                    'input_ssim': baseline['ssim'],
                }
            )
            save_rgb(output / 'images' / sample['filename'], restored)

    best = restoration_summary(rows)
    best.update(
        parameters=parameters,
        images=len(records),
        selection=selection,
        elapsed_seconds=time.perf_counter() - started,
        size_padding=size_padding,
    )
    for key in ('png_psnr', 'png_ssim', 'float_psnr', 'float_ssim'):
        best[key] = sum(row[key] for row in rows) / len(rows)
    if name == 'wiener':
        best['eta'] = parameters['eta']
    write_csv(output / 'scores.csv', rows)
    save_json(output / 'trial.json', best)
    print(json.dumps(best), flush=True)
    result = dict(best)
    result.update(
        trials=[best],
        metrics=f'mean per-image full-frame RGB {args.metric_output} PSNR/SSIM; PNG uses floor(clamp(x,0,1)*255+0.5)',
        primary_metric=args.metric_output,
        format='deblur_evaluation_v2',
        checkpoint_update=checkpoint.get('update') if checkpoint else None,
        model_weights=checkpoint.get('model_weights') if checkpoint else 'classical',
        validation_data_override=validation_override,
        training_kernel=training_kernel_metadata,
        inference=options,
        weights_sha256=sha256(resolve(weights)) if weights else None,
        kernel=kernel_metadata,
        classifier=classifier_metadata,
        initialization=initialization,
        config=config,
        validation_set=validation_set,
        data_provenance=data_provenance,
        parameters_source=parameters_source,
        selection_metric=f'mean {args.metric_output} RGB PSNR, then SSIM',
        validation_records=[
            {**row, 'hq_sha256': sha256(row['hq_path']), 'lq_sha256': sha256(row['lq_path'])}
            for row in records
        ],
    )
    if selection == 'oracle':
        result['oracle'] = 'assignment pseudo-label, not a known physical ground-truth kernel'
    if validation_set == 'c4':
        result.update(
            validation_protocol=data_provenance.get('c4_validation_protocol', 'synthetic_c4_v1'),
            synthetic_count=sum(row.get('source') == 'synthetic' for row in records),
            original_count=sum(row.get('source') == 'original' for row in records),
        )

    save_json(output / 'summary.json', result)
    if name in BASELINES:
        save_json(
            output / 'selection.json',
            {
                'model': name,
                'parameters': best['parameters'],
                'selection': selection,
                'assignments_sha256': sha256(resolve(config['dataset']['assignments'])),
                'kernel': kernel_metadata,
                'classifier': classifier_metadata,
                'tuned_on_validation': False,
                'validation_set': validation_set,
                'parameters_source': parameters_source,
                'selection_metric': result['selection_metric'],
                'png_psnr': best['png_psnr'],
                'png_ssim': best['png_ssim'],
            },
        )

    print(f'Saved validation results: {output}', flush=True)


if __name__ == '__main__':
    main()
