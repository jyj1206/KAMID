import argparse
import json
import os
import shutil
import time
from collections import Counter
from datetime import timedelta
from itertools import chain, islice

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from builds.build_dataloader import IterationBatchSampler
from builds.build_model import build_deblur_model
from datasets.paired_image_datasets import PairedImageDataset
from kernel_estimation.kernel_ops import expand_kernel_rotations, load_kernel_pool
from test_classifier import predict_test_kernels, switch_resume_classifier
from utils.utils_ablation import (
    EarlyStopping,
    allows_stopping_extension,
    initialize_from_snapshot,
    parameter_summary,
    replay_early_stopping,
)
from utils.utils_checkpoint import (
    load_deblur_classifier,
    save_checkpoint,
)
from utils.utils_config import (
    normalize_online_photometric_checkpoint,
    read_deblur_config,
    save_config,
    uses_online_photometric,
)
from utils.utils_dataset_records import (
    build_c4_validation_records,
    build_deblur_records,
    rotation_count,
)
from utils.utils_deblur import (
    ModelEMA,
    adaptive_reblur_weight,
    gt_reblur_l1,
    learning_rate,
    restoration_loss,
    restore,
)
from utils.utils_deblur_experiments import (
    DEFAULT_DEBLUR_CONFIG,
    named_deblur_result,
    normalize_legacy_checkpoint_recipe,
)
from utils.utils_div2k_validation import INTERVAL, MANIFEST, Div2KValidation
from utils.utils_io import resolve, save_json, save_rgb, sha256, write_csv
from utils.utils_metric import (
    metrics_from_images,
    restoration_summary,
    training_restoration_metrics,
)
from utils.utils_reconstruction_details import ReconstructionDetails
from utils.utils_runtime import configure_runtime, seed_all
from utils.utils_tensorboard import TrainingLogger, ValidationGrids
from utils.utils_transforms import get_transforms
from utils.utils_visualization import plot_deblur_history as plot_history


def optimizer_batches(loader, accumulation):
    batches = iter(loader)
    for first in batches:
        yield chain((first,), islice(batches, accumulation - 1))


def validation_input_metrics(cache, index, image, target):
    if index not in cache:
        cache[index] = metrics_from_images(image, target)
    return cache[index]


def allows_budget_extension(saved, config):
    saved_training, training = saved['training'], config['training']
    if not all(saved.get(key) == config.get(key) for key in set(saved) | set(config) if key != 'training'):
        return False
    old_stopping = saved_training.get('early_stopping')
    stopping = training.get('early_stopping')
    if not stopping:
        return False
    old_limit = saved_training['iterations']
    if old_stopping:
        if old_limit != training['iterations'] or not allows_stopping_extension(old_stopping, stopping):
            return False
    elif not (old_limit < training['iterations'] and stopping['min_updates'] == old_limit):
        return False

    if saved_training.get('schedule_iterations', old_limit) != training.get(
        'schedule_iterations', training['iterations']
    ):
        return False
    if not set(saved_training['milestones']) <= set(training['milestones']):
        return False
    allowed = {'iterations', 'milestones', 'early_stopping'}
    return all(
        saved_training.get(key) == training.get(key)
        for key in set(saved_training) | set(training)
        if key not in allowed
    )


def main():
    parser = argparse.ArgumentParser(description='Train KAMID or an unconditioned restoration backbone.')
    parser.add_argument(
        '--config', help=f'Default: {DEFAULT_DEBLUR_CONFIG}. On resume, use the checkpoint config.'
    )
    parser.add_argument('--device')
    parser.add_argument('--output-dir')
    parser.add_argument('--resume', help='Resume last.pt in its original output directory')
    parser.add_argument(
        '--extend-budget',
        action='store_true',
        help='Resume a checkpoint with a longer training budget or later early stopping.',
    )
    parser.add_argument(
        '--tensorboard-dir',
        default='tensorboard',
        help='Shared TensorBoard root; task and experiment subdirectories are added automatically.',
    )
    parser.add_argument('--no-tensorboard', action='store_true')
    parser.add_argument(
        '--validation-padding',
        choices=('zero', 'replicate'),
        help='Override size matching for validation. A resume with a new mode starts new best records.',
    )
    args = parser.parse_args()
    if args.extend_budget and not (args.resume and args.config):
        parser.error('--extend-budget requires both --resume and --config.')

    resume = None
    resume_path = resolve(args.resume) if args.resume else None
    if resume_path is not None:
        if resume_path.name != 'last.pt':
            raise ValueError('Resume from last.pt; milestone checkpoints are for evaluation.')
        resume = torch.load(resume_path, map_location='cpu', weights_only=True)
        if resume.get('format') != 'kamid_deblur_v1':
            raise ValueError('Expected a checkpoint produced by train_deblur.py.')
        resume['config'] = normalize_legacy_checkpoint_recipe(resume['config'])
        normalize_online_photometric_checkpoint(resume)

    config = (
        read_deblur_config(args.config or DEFAULT_DEBLUR_CONFIG)
        if args.config is not None or resume is None
        else resume['config']
    )
    if not config.get('training'):
        parser.error('This config is inference-only. Use evaluation_deblur.py or test_deblur.py.')

    training = config['training']
    final_training = training.get('mode', 'split') == 'final'
    runtime = config['runtime']
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0')) if world_size > 1 else 0
    distributed = world_size > 1
    primary_rank = rank == 0
    requested_device = args.device or runtime['device']
    if distributed and requested_device.startswith('cuda'):
        requested_device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
        torch.cuda.set_device(torch.device(requested_device))
    device = configure_runtime(runtime, requested_device)
    if distributed:
        if (
            training.get('early_stopping')
            or training.get('validate_initial')
            or final_training
            or args.validation_padding
        ):
            raise ValueError(
                'Distributed restoration uses a fixed split-training budget and validation protocol.'
            )
        dist.init_process_group('nccl' if device.type == 'cuda' else 'gloo', timeout=timedelta(minutes=15))

    requested_output = args.output_dir or (
        resume_path.parent if resume_path is not None else config['experiment']['output_dir']
    )
    output = named_deblur_result(requested_output) or resolve(requested_output)
    if resume is not None:
        saved_output = resume['config']['experiment']['output_dir']
        stored = named_deblur_result(saved_output) or resolve(saved_output).resolve()
        requested = (
            named_deblur_result(config['experiment']['output_dir'])
            or resolve(config['experiment']['output_dir']).resolve()
        )
        if stored == requested:
            config = {**config, 'experiment': {**config['experiment'], 'output_dir': saved_output}}
        saved_validation = resume['config'].get('validation', {})
        if 'size_padding' in saved_validation and 'size_padding' not in config.get('validation', {}):
            config = {
                **config,
                'validation': {
                    **config.get('validation', {}),
                    'size_padding': saved_validation['size_padding'],
                },
            }

        switch_resume_classifier(resume, config)
        if resume['config'] != config and not (
            args.extend_budget and allows_budget_extension(resume['config'], config)
        ):
            raise ValueError('Resume requires the same deblur config, including the iteration budget.')
        if resume_path.parent.resolve() != output.resolve():
            raise ValueError('Resume in the original output directory.')
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')

    previous_padding = resume['config'].get('validation', {}).get('size_padding', 'zero') if resume else None
    validation_options = config.get('validation', {})
    size_padding = args.validation_padding or validation_options.get(
        'size_padding', previous_padding or 'replicate'
    )
    padding_changed = bool(resume and not final_training and previous_padding != size_padding)
    if not final_training:
        config = {**config, 'validation': {**validation_options, 'size_padding': size_padding}}

    conditioned = config['model']['name'] == 'kamid'
    kernels = None
    kernel_metadata = None
    classifier_metadata = None

    if conditioned:
        base_kernels, kernel_metadata = load_kernel_pool(
            config['kernel']['path'], config['dataset']['assignments']
        )
        kernels = expand_kernel_rotations(base_kernels, rotation_count(config))
        if kernels.shape[-1] != config['model']['args'].get('kernel_size', 41):
            raise ValueError('Kernel pool size differs from model.args.kernel_size.')
        classifier, classifier_metadata = load_deblur_classifier(
            config,
            device,
            resume['classifier'] if resume else None,
        )

    legacy_c4_mix = resume is not None and 'c4_training_mix' not in resume['provenance']
    train_records, val_records, provenance = build_deblur_records(config, legacy_c4_mix=legacy_c4_mix)
    c4_val_records, c4_provenance = ([], {}) if final_training else build_c4_validation_records(config)
    provenance.update(c4_provenance)
    gt_reblur_kernels = None

    if training.get('gt_reblur_kernel_path'):
        gt_bank, gt_metadata = load_kernel_pool(
            training['gt_reblur_kernel_path'], config['dataset']['assignments']
        )
        gt_reblur_kernels = expand_kernel_rotations(gt_bank, rotation_count(config))
        if gt_reblur_kernels.shape != kernels.shape:
            raise ValueError('GT reblur kernels must match the assigned classes and spatial kernel size.')
        provenance['gt_reblur_kernel'] = gt_metadata

    pair_rotation = config['dataset'].get('synthetic_pair_rotation', False)
    original_pair_rotation = config['dataset'].get('original_pair_rotation', False)
    cache_folder = config['dataset'].get('synthetic_clean_cache')
    photometric = config['dataset'].get('paired_photometric')
    online_blur = config['dataset'].get('synthetic_online_blur', False)
    online_photo = uses_online_photometric(config['dataset'])
    noise_sigma = None
    online_blur_kernels = None
    if online_blur:
        synthetic_bank, _ = load_kernel_pool(config['synthetic']['kernels'], config['dataset']['assignments'])
        online_blur_kernels = expand_kernel_rotations(synthetic_bank, rotation_count(config)).numpy()

    if cache_folder:
        cache_folder = resolve(cache_folder)
        manifest_path = cache_folder / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get('format') != 'clean_blur_float32_v1'
            or manifest.get('synthetic_manifest_sha256') != provenance['synthetic_manifest_sha256']
        ):
            raise ValueError('The clean blur cache was built from a different synthetic dataset.')
        names = {
            f'{resolve(row["lq_path"]).stem}.npy' for row in train_records if row.get('source') == 'synthetic'
        }
        files = manifest.get('files', {})
        if not names <= files.keys() or any(
            (cache_folder / name).stat().st_size != files[name] for name in names
        ):
            raise ValueError('The clean blur cache is incomplete or changed.')
        provenance['synthetic_clean_cache_sha256'] = sha256(manifest_path)
    if (cache_folder or online_blur or online_photo) and (config['dataset'].get('add_synthetic_noise', True)):
        settings = provenance['synthetic_settings']
        noise_sigma = (settings['sigma_min'], settings['sigma_max'])

    if conditioned:
        test_dir = config['dataset'].get('test_dir')
        if primary_rank and test_dir and resolve(test_dir).is_dir():
            predict_test_kernels(
                classifier_metadata['path'],
                test_dir,
                device,
                model=classifier,
                expected_weights_sha256=classifier_metadata['sha256'],
            )
        del classifier

    if resume and not final_training and resume.get('validation_selection') != 'oracle':
        raise ValueError(
            'Resume requires a checkpoint whose validation used recorded labels; classifier-based best scores cannot be mixed.'
        )
    if resume and resume.get('world_size', 1) != world_size:
        raise ValueError('Resume requires the original number of distributed workers.')

    photometric_kernels = None
    if photometric is not None:
        photo_path = config['dataset'].get('photometric_kernel_path')
        if photo_path:
            photo_bank, photo_metadata = load_kernel_pool(photo_path, config['dataset']['assignments'])
            photometric_kernels = expand_kernel_rotations(photo_bank, rotation_count(config))
            provenance['photometric_kernel'] = photo_metadata
        elif conditioned:
            photometric_kernels = kernels
        else:
            base_kernels, _ = load_kernel_pool(config['kernel']['path'], config['dataset']['assignments'])
            photometric_kernels = expand_kernel_rotations(base_kernels, rotation_count(config))

    if resume and any(
        (
            resume['provenance'] != provenance,
            resume['train_records'] != train_records,
            resume['val_records'] != val_records,
            resume.get('c4_val_records', []) != c4_val_records,
            resume['kernel_metadata'] != kernel_metadata,
        )
    ):
        raise ValueError('Training data, validation data or kernel artifacts changed.')

    seed_all(runtime['seed'])
    model = build_deblur_model(config)
    initialization = resume['initialization'] if resume else None

    if resume:
        model.load_state_dict(resume.get('training_model', resume['model']))
    elif training.get('initialization_snapshot'):
        initialization = initialize_from_snapshot(model, training['initialization_snapshot'])

    kernel_input = getattr(model, 'kernel_input', 'assigned')
    if kernel_input in ('constant', 'mean'):
        expected_constant = (base_kernels if kernel_input == 'mean' else kernels).mean(0, keepdim=True)
        if resume:
            if not torch.equal(model.constant_kernel, expected_constant):
                raise ValueError('Constant kernel changed on resume.')
        else:
            model.constant_kernel.copy_(expected_constant)

    trainable_scope = parameter_summary(model)
    model.to(device)
    training_model = (
        DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == 'cuda' else None,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            find_unused_parameters=True,
        )
        if distributed
        else model
    )
    ema = ModelEMA(model, training['ema_decay']) if primary_rank and training.get('ema_decay', 0) else None

    if ema is not None:
        if resume:
            if 'training_model' not in resume or resume.get('model_weights') != 'ema':
                raise ValueError('EMA resume requires both training and EMA weights.')
            ema.model.load_state_dict(resume['model'])

        print(f'EMA: decay={ema.decay}; validation and inference use EMA weights.', flush=True)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=training['lr'],
        betas=tuple(training['betas']),
        weight_decay=training['weight_decay'],
    )

    update = resume['update'] if resume else 0
    best = resume['best'] if resume else None
    best_c4 = resume.get('best_c4') if resume else None
    best_raw = resume.get('best_raw') if resume else None
    best_c4_raw = resume.get('best_c4_raw') if resume else None
    history = resume['history'] if resume else {'train': [], 'validation': []}
    stop_state = resume.get('early_stopping') if resume else None
    if args.extend_budget and stop_state and stop_state['options'] != training['early_stopping']:
        stop_state = None
    early_stopper = None
    if training.get('early_stopping'):
        previous_scores = history.get('validation', [])
        if final_training:
            previous_scores = [
                dict(update=row['update'], psnr=row['sets']['1000']['psnr'])
                for row in history.get('validation_div2k', [])
            ]
        early_stopper = (
            replay_early_stopping(training['early_stopping'], previous_scores)
            if resume and stop_state is None
            else EarlyStopping(training['early_stopping'], stop_state)
        )
    if early_stopper and early_stopper.stopped:
        print(f'Already early-stopped at update {update}.', flush=True)
        return
    revalidate_on_resume = bool(resume and resume.get('data_migration', {}).get('revalidate_pending'))
    validate_initial = bool(not resume and training.get('validate_initial', False))
    if padding_changed:
        history = {'train': history['train']}
        best = best_c4 = best_raw = best_c4_raw = None
    if not final_training:
        history.setdefault('validation', [])
    if c4_val_records:
        history.setdefault('validation_c4', [])
    if ema is not None:
        history.setdefault('validation_raw', [])
        if c4_val_records:
            history.setdefault('validation_c4_raw', [])

    if resume:
        optimizer.load_state_dict(resume['optimizer'])
        torch.set_rng_state(resume['rng'])
        if device.type == 'cuda' and resume['cuda_rng'] is not None:
            torch.cuda.set_rng_state(resume['cuda_rng'], device)
        print(f'Resuming deblur: update={update}/{training["iterations"]}; {output}', flush=True)

    if update >= training['iterations'] and not revalidate_on_resume:
        print(f'Already completed {update} iterations: {output}')
        return
    if padding_changed:
        archive = output / f'validation_{previous_padding}_before_{size_padding}_{update}'
        archive.mkdir(exist_ok=True)
        artifacts = (
            'validation',
            'validation_c4',
            'validation_raw',
            'validation_c4_raw',
            'validation_grids',
            'validation_grids_raw',
            'best.pt',
            'best_c4.pt',
            'best_raw.pt',
            'best_c4_raw.pt',
        )

        for name in artifacts:
            path = output / name
            if path.exists():
                path.rename(archive / name)

        for name in ('history', 'dataset_summary'):
            path = output / f'{name}.json'
            backup = archive / f'{name}_previous.json'
            if path.exists() and not backup.exists():
                shutil.copyfile(path, backup)

        save_json(output / 'history.json', history)
        save_checkpoint(
            output / 'last.pt',
            {
                **resume,
                'config': config,
                'history': history,
                'best': None,
                'best_c4': None,
                'best_raw': None,
                'best_c4_raw': None,
            },
        )
        print(
            f'Validation size padding: {previous_padding} -> {size_padding}; previous bests: {archive}',
            flush=True,
        )

    logger = TrainingLogger(
        'deblur',
        output,
        args.tensorboard_dir,
        resume_step=update if resume else None,
        enabled=primary_rank and not args.no_tensorboard,
        reset_history=padding_changed or revalidate_on_resume,
    )
    logger.replay_history(history)
    grids = None if final_training or not primary_rank else ValidationGrids(output, val_records, logger)

    transform = get_transforms('train')
    train_dataset = PairedImageDataset(
        records=train_records,
        patch_size=config['dataset']['crop_size'],
        transform=transform,
        synthetic_pair_rotation=pair_rotation,
        original_pair_rotation=original_pair_rotation,
        clean_blur_cache=cache_folder,
        noise_sigma=noise_sigma,
        photometric=photometric,
        photometric_kernels=photometric_kernels,
        online_blur_kernels=online_blur_kernels,
        synthetic_hq_reflection=config['dataset'].get('synthetic_hq_reflection', False),
    )
    val_dataset = None if final_training else PairedImageDataset(records=val_records, transform=transform)
    c4_val_dataset = (
        PairedImageDataset(records=c4_val_records, transform=transform) if c4_val_records else None
    )
    external_val = None
    if final_training:
        manifest = config['dataset'].get('div2k_validation_manifest', MANIFEST)
        external_val = Div2KValidation(manifest, config['kernel']['path'], output, history)
    accumulation = training.get('gradient_accumulation_steps', 1)
    sampler = IterationBatchSampler(
        len(train_records),
        training['batch_size'],
        training['iterations'] * accumulation,
        runtime['seed'],
        start=update * accumulation,
        rank=rank,
        world_size=world_size,
    )
    loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=runtime['num_workers'],
        pin_memory=device.type == 'cuda',
        persistent_workers=runtime['num_workers'] > 0,
        generator=torch.Generator().manual_seed(runtime['seed']),
        multiprocessing_context='spawn' if runtime['num_workers'] else None,
    )
    use_amp = False
    if runtime['amp'] and device.type == 'cuda':
        with torch.cuda.device(device):
            use_amp = torch.cuda.is_bf16_supported()
    device_kernels = kernels.to(device) if kernels is not None else None
    device_gt_reblur_kernels = gt_reblur_kernels.to(device) if gt_reblur_kernels is not None else None
    val_input_metrics = {}
    c4_input_metrics = {}

    output.mkdir(parents=True, exist_ok=True)
    if primary_rank:
        save_config(config, output / 'config.yaml')
    dataset_summary = {
        'train_count': len(train_records),
        'val_count': len(val_records),
        'c4_val_count': len(c4_val_records),
        'c4_synthetic_count': sum(row.get('source') == 'synthetic' for row in c4_val_records),
        'c4_original_count': sum(row.get('source') == 'original' for row in c4_val_records),
        'c4_validation_protocol': provenance.get('c4_validation_protocol', 'synthetic_c4_v1'),
        'source_counts': dict(Counter(row['source'] for row in train_records)),
        'batch_size': training['batch_size'],
        'global_batch_size': training['batch_size'] * world_size * accumulation,
        'gradient_accumulation_steps': accumulation,
        'world_size': world_size,
        'sampling': 'shuffle the entire pool each pass',
        'sources': config['dataset']['sources'],
        'provenance': provenance,
        'synthetic_pair_rotation': pair_rotation,
        'original_pair_rotation': original_pair_rotation,
        'include_aligned_synthetic': config['dataset'].get('include_aligned_synthetic', False),
        'online_noise_source_counts': {
            'synthetic': sum(row['source'] == 'synthetic' for row in train_records)
            if noise_sigma is not None
            else 0,
            'div2k': sum(row['source'] == 'div2k' for row in train_records) if noise_sigma is not None else 0,
            'original': 0,
        },
        'synthetic_noise': 'resampled'
        if noise_sigma is not None
        else ('none' if cache_folder or online_blur or online_photo else 'fixed'),
        'kernel': kernel_metadata,
        'classifier': classifier_metadata,
        'precision': 'bfloat16 autocast' if use_amp else 'float32',
        'ema_decay': training.get('ema_decay', 0),
        'reconstruction_loss': training.get('loss', 'l1'),
        'reconstruction_details': training.get('reconstruction_details'),
        'reblur_target': training.get('reblur_target'),
        'reblur_weight': training.get('reblur_weight', 0),
        'adaptive_reblur': training.get('adaptive_reblur'),
        'paired_photometric': photometric,
        'conditioning_stages': list(model.backbone.conditioning_stages),
        'conditioning_blocks': {str(k): list(v) for k, v in model.backbone.conditioning_blocks.items()},
        'kernel_input': getattr(model, 'kernel_input', 'assigned'),
        'trainable_scope': trainable_scope,
        'initialization': initialization,
        'early_stopping': training.get('early_stopping'),
        'evaluation_weights': 'raw_and_ema' if ema is not None else 'raw',
        'training_mode': 'final' if final_training else 'split',
        'validation_selection': 'none' if final_training or not conditioned else 'oracle',
        'validation_size_padding': size_padding,
        'validation': 'DIV2K validation with 50 HQs and 20 oriented kernels'
        if final_training
        else 'full RGB, no border exclusion, clamped float output before PNG quantization',
    }
    if primary_rank:
        save_json(output / 'dataset_summary.json', dataset_summary)
    checkpoint = {
        'format': 'kamid_deblur_v1',
        'config': config,
        'initialization': initialization,
        'train_records': train_records,
        'val_records': val_records,
        'provenance': provenance,
        'c4_val_records': c4_val_records,
        'validation_selection': 'none' if final_training else 'oracle',
        'kernels': kernels,
        'kernel_metadata': kernel_metadata,
        'classifier': classifier_metadata,
        'world_size': world_size,
    }
    if resume and resume.get('data_migration'):
        checkpoint['data_migration'] = dict(resume['data_migration'])
    start_time = time.monotonic()
    loss_sum = resume.get('loss_sum', 0.0) if resume else 0.0
    loss_count = resume.get('loss_count', 0) if resume else 0
    l1_sum = resume.get('l1_sum', loss_sum) if resume else 0.0
    reconstruction_sum = resume.get('reconstruction_sum', loss_sum) if resume else 0.0
    reblur_sum = resume.get('reblur_sum', 0.0) if resume else 0.0
    lambda_sum = resume.get('lambda_sum', 0.0) if resume else 0.0
    weighted_reblur_sum = resume.get('weighted_reblur_sum', 0.0) if resume else 0.0
    detail_weights = training.get('reconstruction_details', {})
    details = (
        ReconstructionDetails(detail_weights, device, distributed=distributed) if detail_weights else None
    )
    saved_detail_sums = resume.get('detail_loss_sums', {}) if resume else {}
    detail_loss_sums = {name: saved_detail_sums.get(name, 0.0) for name in detail_weights}
    gradient_name = 'psnr' if training.get('loss') == 'psnr' else 'reconstruction'
    model.train()

    batches = optimizer_batches(loader, accumulation)
    progress = tqdm(
        chain([None], batches) if revalidate_on_resume or validate_initial else batches,
        total=training['iterations'] + int(revalidate_on_resume or validate_initial),
        initial=update,
        desc='Train',
        unit='step',
        dynamic_ncols=True,
        disable=not primary_rank,
    )
    for batch_group in progress:
        validation_only = batch_group is None
        if not validation_only:
            for group in optimizer.param_groups:
                group['lr'] = learning_rate(training, update + 1)
            optimizer.zero_grad(set_to_none=True)
            for microstep, batch in enumerate(batch_group, 1):
                lq, hq, mask = (batch[key].to(device) for key in ('lq', 'hq', 'mask'))
                selected = device_kernels[batch['cluster_id'].to(device)] if conditioned else None

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    restored = training_model(lq, selected)
                    reconstruction_loss, batch_l1 = restoration_loss(
                        restored, hq, mask, training.get('loss', 'l1')
                    )
                    if training.get('reblur_weight', 0):
                        if device_gt_reblur_kernels is not None:
                            gt_kernel = device_gt_reblur_kernels[batch['cluster_id'].to(device)]
                        elif kernel_input == 'mean':
                            gt_kernel = model.constant_kernel.expand(lq.shape[0], -1, -1)
                        else:
                            gt_kernel = selected

                        reblur_loss = gt_reblur_l1(restored, hq, gt_kernel, mask)
                    else:
                        reblur_loss = reconstruction_loss.new_zeros(())

                if details is not None:
                    detail_terms = details(restored, hq, mask)
                    for name, term in detail_terms.items():
                        reconstruction_loss = reconstruction_loss + detail_weights[name] * term
                        detail_loss_sums[name] += float(term.detach())

                adaptive = training.get('adaptive_reblur')
                reblur_weight = training.get('reblur_weight', 0)
                if adaptive:
                    reblur_weight, adaptive_gp, adaptive_gr = adaptive_reblur_weight(
                        reconstruction_loss,
                        reblur_loss,
                        model.backbone.ending.weight,
                        epsilon=adaptive['epsilon'],
                        max_weight=adaptive['max_weight'],
                        scale=adaptive['scale'],
                        distributed=distributed,
                    )

                loss = reconstruction_loss + reblur_weight * reblur_loss
                if (
                    microstep == accumulation
                    and training.get('reblur_weight', 0)
                    and (update == 0 or (update + 1) % training['log_every'] == 0)
                ):
                    coordinate = model.backbone.ending.weight
                    gp = (
                        adaptive_gp
                        if adaptive
                        else torch.autograd.grad(reconstruction_loss, coordinate, retain_graph=True)[0]
                        .detach()
                        .float()
                    )
                    gr = (
                        adaptive_gr
                        if adaptive
                        else torch.autograd.grad(reblur_loss, coordinate, retain_graph=True)[0]
                        .detach()
                        .float()
                    )
                    np, nr = gp.norm().item(), gr.norm().item()
                    lambda_value = float(reblur_weight)
                    diagnostic = {
                        'update': update + 1,
                        f'{gradient_name}_gradient_norm': np,
                        'reblur_gradient_norm': nr,
                        'reblur_weight': lambda_value,
                        f'weighted_reblur_to_{gradient_name}_ratio': lambda_value * nr / np
                        if np > 1e-15
                        else None,
                        'cosine': (gp * gr).sum().item() / (np * nr) if np * nr > 1e-20 else None,
                    }
                    history.setdefault('loss_gradients', []).append(diagnostic)
                    logger.scalars(
                        'loss_gradients',
                        {k: v for k, v in diagnostic.items() if k != 'update' and v is not None},
                        update + 1,
                    )

                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training loss.')
                (loss / accumulation).backward()
                loss_sum += loss.item()
                l1_sum += batch_l1.item()
                loss_count += 1
                reconstruction_sum += reconstruction_loss.item()
                reblur_sum += reblur_loss.item()
                lambda_sum += float(reblur_weight)
                weighted_reblur_sum += float((reblur_weight * reblur_loss).detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), training['grad_clip'], error_if_nonfinite=True)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            update += 1
            if not primary_rank:
                continue

            progress.set_postfix(
                loss=f'{loss_sum / loss_count:.5f}',
                lr=f'{optimizer.param_groups[0]["lr"]:.2e}',
                refresh=False,
            )

        final = update == training['iterations']
        if not validation_only and (update % training['log_every'] == 0 or final):
            crop_metrics = training_restoration_metrics(restored, hq, mask)
            log = {
                'update': update,
                'loss': loss_sum / loss_count,
                'l1_loss': l1_sum / loss_count,
                'loss_name': training.get('loss', 'l1'),
                'reconstruction_loss': reconstruction_sum / loss_count,
                'reblur_loss': reblur_sum / loss_count,
                'mean_lambda': lambda_sum / loss_count,
                'weighted_reblur_loss': weighted_reblur_sum / loss_count,
                'lr': optimizer.param_groups[0]['lr'],
                **crop_metrics,
            }
            if details is not None:
                detail_logs = {f'{name}_loss': total / loss_count for name, total in detail_loss_sums.items()}
                log.update(detail_logs)
                logger.scalars('reconstruction_details', detail_logs, update)
                detail_loss_sums = dict.fromkeys(detail_weights, 0.0)

            history['train'].append(log)
            logger.scalars('train', {'loss': log['loss'], 'l1': log['l1_loss'], **crop_metrics}, update)
            logger.scalars('learning_rate', {'lr': log['lr']}, update)
            logger.scalars(
                'reblur', {k: log[k] for k in ('mean_lambda', 'reblur_loss', 'weighted_reblur_loss')}, update
            )
            logger.flush()
            tqdm.write(json.dumps(log))
            loss_sum = 0.0
            l1_sum = 0.0
            loss_count = 0
            reconstruction_sum = reblur_sum = 0.0
            lambda_sum = weighted_reblur_sum = 0.0

        validation_due = not final_training and (
            validation_only
            or update % training['validate_every'] == 0
            or final
            or update in training['milestones']
        )
        improved = False
        c4_improved = False
        raw_improved = c4_raw_improved = False

        if validation_due:
            validation_started = time.monotonic()
            variants = [('raw', model), ('ema', ema.model)] if ema is not None else [('raw', model)]
            for weight_kind, evaluation_model in variants:
                primary = ema is None or weight_kind == 'ema'
                val_key = 'validation' if primary else 'validation_raw'
                c4_key = 'validation_c4' if primary else 'validation_c4_raw'
                val_tag = 'val' if primary else 'val_raw'
                best_tag = 'best' if primary else 'best_raw'
                evaluation_model.eval()
                scores = []
                images = []

                with torch.inference_mode():
                    for index, row in enumerate(
                        tqdm(
                            val_records,
                            desc='Validation',
                            unit='image',
                            dynamic_ncols=True,
                            leave=False,
                        )
                    ):
                        sample = val_dataset[index]
                        inputs = sample['lq'].unsqueeze(0).to(device)
                        target = sample['hq'].unsqueeze(0).to(device)
                        cluster = row['cluster_id'] if conditioned else None
                        kernel = device_kernels[cluster : cluster + 1] if conditioned else None
                        restored = restore(
                            evaluation_model, inputs, kernel, size_padding=size_padding
                        ).float()
                        if not torch.isfinite(restored).all():
                            raise RuntimeError('Non-finite validation image.')
                        validation_loss = (restored - target).abs().mean().item()
                        restored = restored.clamp(0, 1)
                        metrics = metrics_from_images(restored, target)
                        baseline = validation_input_metrics(val_input_metrics, index, inputs, target)
                        scores.append(
                            {
                                'image_id': row['image_id'],
                                'filename': sample['filename'],
                                'cluster_id': cluster,
                                **metrics,
                                'loss': validation_loss,
                                'input_psnr': baseline['psnr'],
                                'input_ssim': baseline['ssim'],
                            }
                        )
                        images.append((sample['filename'], restored.cpu()))

                summary = restoration_summary(scores)
                summary['loss'] = sum(row['loss'] for row in scores) / len(scores)
                summary['update'] = update
                summary['model_weights'] = weight_kind
                summary['size_padding'] = size_padding
                summary['selection'] = 'oracle' if conditioned else 'unconditioned'
                history[val_key].append(summary)
                previous = best if primary else best_raw
                variant_improved = previous is None or (float(summary['psnr']), summary['ssim']) > (
                    float(previous['psnr']),
                    previous['ssim'],
                )

                if primary:
                    improved = variant_improved
                    if improved:
                        best = summary.copy()
                else:
                    raw_improved = variant_improved
                    if raw_improved:
                        best_raw = summary.copy()

                if variant_improved:
                    for filename, image in images:
                        save_rgb(output / val_key / 'images' / filename, image)
                    write_csv(output / val_key / 'scores.csv', scores)
                    save_json(output / val_key / 'summary.json', summary)

                displayed_summary = {
                    key: value for key, value in summary.items() if not key.startswith('input_')
                }
                tqdm.write(f'Validation: {json.dumps(displayed_summary)}')
                logger.scalars(val_tag, {key: summary[key] for key in ('loss', 'psnr', 'ssim')}, update)
                current_best = best if primary else best_raw
                logger.scalars(best_tag, {key: current_best[key] for key in ('psnr', 'ssim')}, update)
                grids.save([image for _, image in images], scores, summary, update, raw=not primary)

                if c4_val_records:
                    c4_scores = []
                    with torch.inference_mode():
                        for index, row in enumerate(
                            tqdm(
                                c4_val_records, desc='C4 validation', unit='image', leave=False, disable=True
                            )
                        ):
                            sample = c4_val_dataset[index]
                            inputs = sample['lq'].unsqueeze(0).to(device)
                            target = sample['hq'].unsqueeze(0).to(device)
                            cluster = row['cluster_id'] if conditioned else None
                            kernel = device_kernels[cluster : cluster + 1] if conditioned else None
                            restored = restore(
                                evaluation_model, inputs, kernel, size_padding=size_padding
                            ).float()
                            if not torch.isfinite(restored).all():
                                raise RuntimeError('Non-finite C4 validation image.')
                            loss_value = (restored - target).abs().mean().item()
                            metrics = metrics_from_images(restored.clamp(0, 1), target)
                            baseline = validation_input_metrics(c4_input_metrics, index, inputs, target)
                            c4_scores.append(
                                {
                                    'image_id': row['image_id'],
                                    'filename': sample['filename'],
                                    'cluster_id': cluster,
                                    **metrics,
                                    'loss': loss_value,
                                    'input_psnr': baseline['psnr'],
                                    'input_ssim': baseline['ssim'],
                                }
                            )

                    c4_summary = restoration_summary(c4_scores)
                    c4_summary.update(
                        loss=sum(row['loss'] for row in c4_scores) / len(c4_scores),
                        update=update,
                        selection='oracle' if conditioned else 'unconditioned',
                    )
                    c4_summary['model_weights'] = weight_kind
                    c4_summary['size_padding'] = size_padding
                    c4_summary['validation_protocol'] = provenance.get(
                        'c4_validation_protocol', 'synthetic_c4_v1'
                    )
                    c4_summary['synthetic_count'] = sum(
                        row.get('source') == 'synthetic' for row in c4_val_records
                    )
                    c4_summary['original_count'] = sum(
                        row.get('source') == 'original' for row in c4_val_records
                    )
                    history[c4_key].append(c4_summary)
                    previous_c4 = best_c4 if primary else best_c4_raw
                    variant_c4_improved = previous_c4 is None or (
                        float(c4_summary['psnr']),
                        c4_summary['ssim'],
                    ) > (float(previous_c4['psnr']), previous_c4['ssim'])

                    if primary:
                        c4_improved = variant_c4_improved
                        if c4_improved:
                            best_c4 = c4_summary.copy()
                    else:
                        c4_raw_improved = variant_c4_improved
                        if c4_raw_improved:
                            best_c4_raw = c4_summary.copy()

                    if variant_c4_improved:
                        (output / c4_key).mkdir(parents=True, exist_ok=True)
                        write_csv(output / c4_key / 'scores.csv', c4_scores)
                        save_json(output / c4_key / 'summary.json', c4_summary)

                    logger.scalars(
                        'val_c4' if primary else 'val_c4_raw',
                        {key: c4_summary[key] for key in ('loss', 'psnr', 'ssim')},
                        update,
                    )
                    current_best_c4 = best_c4 if primary else best_c4_raw
                    logger.scalars(
                        'best_c4' if primary else 'best_c4_raw',
                        {key: current_best_c4[key] for key in ('psnr', 'ssim')},
                        update,
                    )

                logger.flush()

            model.train()
            tqdm.write(
                f'Validation time: update={update} seconds={time.monotonic() - validation_started:.2f}'
            )

        external_due = (
            external_val is not None
            and not validation_only
            and (
                final
                or update % training.get('external_validate_every', INTERVAL) == 0
                or update in training['milestones']
            )
        )
        external_improved = False
        if external_due:
            external_metrics, external_improved = external_val.evaluate(
                ema.model, device_kernels, device, update, size_padding, logger
            )
            tqdm.write(f'DIV2K validation at {update}: {external_metrics}')

        stop_requested = False
        if early_stopper and (validation_due or external_due):
            score = external_metrics['psnr'] if external_due else summary['psnr']
            stop_requested = early_stopper.observe(score, update)
            save_json(output / 'early_stopping.json', early_stopper.state_dict())
            if stop_requested:
                final = True
                tqdm.write(f'Early stopping at {update}: {json.dumps(early_stopper.state_dict())}')

        if validation_only and checkpoint.get('data_migration'):
            checkpoint['data_migration']['revalidate_pending'] = False
        periodic_save = (
            external_due
            or validation_only
            or update == 1
            or update % training['save_every'] == 0
            or final
            or update in training['milestones']
        )
        save_due = periodic_save or improved or c4_improved or raw_improved or c4_raw_improved
        if save_due:
            checkpoint.update(
                {
                    'model': (ema.model if ema is not None else model).state_dict(),
                    'model_weights': 'ema' if ema is not None else 'raw',
                    'optimizer': optimizer.state_dict(),
                    'update': update,
                    'best': best,
                    'history': history,
                    'rng': torch.get_rng_state(),
                    'best_c4': best_c4,
                    'best_raw': best_raw,
                    'best_c4_raw': best_c4_raw,
                    'loss_sum': loss_sum,
                    'loss_count': loss_count,
                    'l1_sum': l1_sum,
                    'reconstruction_sum': reconstruction_sum,
                    'reblur_sum': reblur_sum,
                    'lambda_sum': lambda_sum,
                    'weighted_reblur_sum': weighted_reblur_sum,
                    'detail_loss_sums': detail_loss_sums,
                    'cuda_rng': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                    'early_stopping': early_stopper.state_dict() if early_stopper else None,
                    'trainable_scope': trainable_scope,
                }
            )
            if ema is not None:
                checkpoint['training_model'] = model.state_dict()
            if external_improved:
                save_checkpoint(output / 'best_div2k.pt', checkpoint)
            if improved:
                save_checkpoint(output / 'best.pt', checkpoint)
            if c4_improved:
                save_checkpoint(output / 'best_c4.pt', checkpoint)
            if raw_improved or c4_raw_improved:
                raw_checkpoint = {key: value for key, value in checkpoint.items() if key != 'training_model'}
                raw_checkpoint.update(model=model.state_dict(), model_weights='raw')
                if raw_improved:
                    save_checkpoint(output / 'best_raw.pt', raw_checkpoint)
                if c4_raw_improved:
                    save_checkpoint(output / 'best_c4_raw.pt', raw_checkpoint)

            if periodic_save:
                save_checkpoint(output / 'last.pt', checkpoint)
            if final_training and final:
                save_checkpoint(output / 'final.pt', checkpoint)
            if update in training['milestones']:
                save_checkpoint(output / f'iteration_{update}.pt', checkpoint)
                if (output / 'best.pt').exists():
                    shutil.copyfile(output / 'best.pt', output / f'best_at_{update}.pt')
                if (output / 'best_c4.pt').exists():
                    shutil.copyfile(output / 'best_c4.pt', output / f'best_c4_at_{update}.pt')

        if save_due or validation_due:
            save_json(output / 'history.json', history)
        if stop_requested:
            break

    if distributed:
        dist.destroy_process_group()
    if not primary_rank:
        return
    plot_history(history, output / 'learning_curves.png', final_training=final_training)
    save_json(
        output / 'summary.json',
        {
            'best': best,
            'best_c4': best_c4,
            'best_raw': best_raw,
            'best_c4_raw': best_c4_raw,
            'completed_updates': update,
            'session_seconds': time.monotonic() - start_time,
            'termination_reason': 'early_stopping'
            if early_stopper and early_stopper.stopped
            else 'max_iterations',
            'early_stopping': early_stopper.state_dict() if early_stopper else None,
            'trainable_scope': trainable_scope,
        },
    )
    if final_training:
        print(f'Completed {update} iterations. Best DIV2K checkpoint: {output / "best_div2k.pt"}', flush=True)
    else:
        print(f'Completed. Best checkpoint: {output / "best.pt"}', flush=True)

    logger.close()


if __name__ == '__main__':
    main()
