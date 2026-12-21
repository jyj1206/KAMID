from pathlib import Path

import yaml

from .utils_io import normalize_classifier_paths, resolve


def load_config(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def save_config(config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)


def read_classifier_config(path):
    config = normalize_classifier_paths(load_config(resolve(path)))
    from models.classifier.modules.backbone import RESNET_BACKBONES

    if config['model'].get('backbone', 'resnet18') not in RESNET_BACKBONES:
        raise ValueError('Unsupported classifier model.backbone.')
    from utils.utils_dataset_records import rotation_count

    if config['model']['num_classes'] != 5 * rotation_count(config):
        raise ValueError('num_classes must equal 5 * dataset.rotation_count.')
    from utils.utils_metric import (
        CLASSIFIER_LEGACY_SELECTION_POLICY,
        CLASSIFIER_SELECTION_POLICY,
    )

    t = config['training']
    if t.get('selection_policy', CLASSIFIER_SELECTION_POLICY) not in (
        CLASSIFIER_SELECTION_POLICY,
        CLASSIFIER_LEGACY_SELECTION_POLICY,
    ):
        raise ValueError('Unknown training.selection_policy for the kernel classifier.')
    if type(t['batch_size']) is not int or t['batch_size'] <= 0:
        raise ValueError('batch_size must be a positive integer.')
    if t['mode'] != 'original_plus_synthetic':
        raise ValueError(f'Unknown classifier mode: {t["mode"]}')
    budget = 'iterations' if 'iterations' in t else 'epochs'
    if type(t.get(budget)) is not int or t[budget] < 1:
        raise ValueError(f'{budget} must be a positive integer.')
    if not 0 < t['min_lr_ratio'] <= 1 or not 0 < t['warmup_start_ratio'] <= 1:
        raise ValueError('LR ratios must be in (0, 1].')
    if t['warmup_updates'] < 0:
        raise ValueError('Invalid warm-up interval.')
    interval = 'validate_every_updates' if 'validate_every_updates' in t else 'validate_every_epochs'
    if type(t.get(interval)) is not int or t[interval] < 1:
        raise ValueError(f'{interval} must be a positive integer.')
    if type(config['dataset'].get('pad_small_images', False)) is not bool:
        raise ValueError('dataset.pad_small_images must be boolean.')
    if min(t['backbone_lr'], t['head_lr']) <= 0 or t['weight_decay'] < 0:
        raise ValueError('Invalid optimizer settings.')
    if config['dataset']['crop_size'] < 1 or config['dataset']['crop_border'] < 0:
        raise ValueError('Invalid crop settings.')
    return config


def uses_online_photometric(dataset):
    photometric = dataset.get('paired_photometric')
    return isinstance(photometric, dict) and photometric.get('probability') == 1.0


def without_unused_clean_blur_cache(config):
    dataset = config.get('dataset', {})
    if 'synthetic_clean_cache' not in dataset or not uses_online_photometric(dataset):
        return config
    dataset = dict(dataset)
    dataset.pop('synthetic_clean_cache')
    return {**config, 'dataset': dataset}


def normalize_online_photometric_checkpoint(checkpoint):
    saved = checkpoint['config']
    config = without_unused_clean_blur_cache(saved)
    if config is not saved:
        checkpoint['config'] = config
        checkpoint['provenance'].pop('synthetic_clean_cache_sha256', None)


def read_deblur_config(path):
    import math

    from .utils_deblur_experiments import normalize_legacy_checkpoint_recipe

    config = normalize_legacy_checkpoint_recipe(load_config(resolve(path)))
    name = config['model']['name']
    if name not in ('kamid', 'nafnet', 'wiener', 'hqs'):
        raise ValueError('model.name must be kamid, nafnet, wiener or hqs.')
    if name in ('kamid', 'wiener', 'hqs') and not config.get('kernel'):
        raise ValueError('A kernel pool and classifier checkpoint are required.')
    if name not in ('wiener', 'hqs') and config['model']['initialization'] != 'scratch':
        raise ValueError('The restoration models are trained from scratch.')
    if config['runtime']['num_workers'] < 0 or config['runtime']['num_threads'] < 1:
        raise ValueError('Invalid worker or thread count.')

    validation_options = config.get('validation', {})
    if validation_options.get('size_padding', 'zero') not in ('zero', 'replicate'):
        raise ValueError('validation.size_padding must be zero or replicate.')
    validation_selection = validation_options.get('selection', 'oracle')
    if validation_selection not in ('oracle', 'classifier'):
        raise ValueError('Unknown validation kernel selection.')
    if config.get('training') and validation_selection != 'oracle':
        raise ValueError('Deblur training selects best checkpoints using recorded-label validation.')
    options = config.get('inference', {})
    if options.get('selection', 'classifier') != 'classifier' or options.get('tta', 'none') not in (
        'none',
        'c4',
    ):
        raise ValueError('Unsupported inference selection or TTA.')
    if options.get('pooling', 'global') not in ('global', 'local'):
        raise ValueError('Unsupported inference pooling.')
    training = config.get('training')
    if training:
        if name in ('wiener', 'hqs'):
            raise ValueError('Wiener and HQS do not use gradient-based training.')
        if training.get('loss', 'l1') not in ('l1', 'psnr'):
            raise ValueError('training.loss must be l1 or psnr.')
        details = training.get('reconstruction_details', {})
        if (
            not isinstance(details, dict)
            or set(details) - {'fft', 'ssim'}
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in details.values())
        ):
            raise ValueError('FFT and SSIM weights must be finite and positive.')
        ema_decay = training.get('ema_decay', 0)
        if not isinstance(ema_decay, (float, int)) or not 0 <= ema_decay < 1:
            raise ValueError('training.ema_decay must be zero (disabled) or between zero and one.')
        mode = training.get('mode', 'split')
        if mode not in ('split', 'final'):
            raise ValueError('training.mode must be split or final.')
        keys = ('iterations', 'batch_size', 'save_every', 'log_every')
        if mode == 'final' and not ema_decay:
            raise ValueError('DIV2K validation requires EMA.')
        if mode == 'split':
            keys += ('validate_every',)
        elif training.get('validate_every') is not None:
            raise ValueError('Final training does not run validation; omit validate_every or set it to null.')

        for key in keys:
            if type(training[key]) is not int or training[key] < 1:
                raise ValueError(f'training.{key} must be a positive integer.')
        accumulation = training.get('gradient_accumulation_steps', 1)
        if type(accumulation) is not int or accumulation < 1:
            raise ValueError('training.gradient_accumulation_steps must be a positive integer.')
        if 'external_validate_every' in training and (
            type(training['external_validate_every']) is not int or training['external_validate_every'] < 1
        ):
            raise ValueError('training.external_validate_every must be a positive integer.')
        sources = config['dataset']['sources']
        if (
            not isinstance(sources, list)
            or not sources
            or any(source not in ('original', 'synthetic', 'div2k') for source in sources)
        ):
            raise ValueError('dataset.sources must list original, synthetic or div2k.')
        if len(set(sources)) != len(sources) or 'original' not in sources:
            raise ValueError('dataset.sources must include original without duplicates.')
        val_synthetic = config['dataset'].get('validation_synthetic_dir')
        if val_synthetic and (mode != 'final' or 'synthetic' not in sources):
            raise ValueError('validation_synthetic_dir requires final training with synthetic data.')
        if mode == 'final' and 'synthetic' in sources:
            if not val_synthetic:
                raise ValueError('Final synthetic training requires dataset.validation_synthetic_dir.')
            if resolve(val_synthetic).resolve() == resolve(config['dataset']['synthetic_dir']).resolve():
                raise ValueError('Train and validation synthetic directories must be separate.')

        if training['optimizer'] != 'adamw' or training['scheduler'] not in ('constant', 'cosine'):
            raise ValueError('Deblur experiments use AdamW with constant or cosine LR.')
        if training['scheduler'] == 'cosine':
            if (
                not 0 < training['min_lr'] <= training['lr']
                or not 0 <= training.get('warmup_updates', 0) < training['iterations']
            ):
                raise ValueError('Invalid cosine LR or warmup budget.')
            if not 0 < training.get('warmup_start_ratio', 0.01) <= 1:
                raise ValueError('Invalid warmup start ratio.')

        horizon = training.get('schedule_iterations', training['iterations'])
        if type(horizon) is not int or horizon < training['iterations']:
            raise ValueError('The LR schedule horizon must cover all training iterations.')
        pair_rotation = config['dataset'].get('synthetic_pair_rotation', False)
        clean_cache = config['dataset'].get('synthetic_clean_cache')
        online_photo = uses_online_photometric(config['dataset'])
        manifest_only = config['dataset'].get('synthetic_manifest_only', False)
        online_blur = config['dataset'].get('synthetic_online_blur', False)
        if type(online_blur) is not bool:
            raise ValueError('dataset.synthetic_online_blur must be true or false.')
        if online_blur and (
            clean_cache
            or config['dataset'].get('paired_photometric') is not None
            or config.get('synthetic', {}).get('boundary') != 'replicate'
        ):
            raise ValueError(
                'Online clean blurring requires Photometric off, replicate padding, and no clean blur cache.'
            )
        if type(manifest_only) is not bool:
            raise ValueError('dataset.synthetic_manifest_only must be true or false.')
        if type(pair_rotation) is not bool:
            raise ValueError('dataset.synthetic_pair_rotation must be true or false.')
        original_pair_rotation = config['dataset'].get('original_pair_rotation', False)
        if type(original_pair_rotation) is not bool:
            raise ValueError('dataset.original_pair_rotation must be true or false.')
        if original_pair_rotation and (not pair_rotation or 'original' not in sources):
            raise ValueError('Original pair rotation requires original data and synthetic_pair_rotation.')
        if pair_rotation or clean_cache or manifest_only or online_blur or online_photo:
            if 'synthetic' not in sources or config['dataset'].get('rotation_count', 1) != 4:
                raise ValueError('Synthetic augmentation requires the C4 synthetic source.')
            if mode == 'final' and not online_photo:
                raise ValueError(
                    'Final synthetic augmentation requires the task C4 pool and online photometric reblurring.'
                )

        if 'div2k' in sources and (
            not online_photo or not config['dataset'].get('div2k_validation_manifest')
        ):
            raise ValueError(
                'DIV2K training requires online photometric augmentation and a held-out manifest.'
            )
        if config['dataset'].get('synthetic_hq_reflection') and not online_photo:
            raise ValueError('HQ reflection requires online photometric augmentation.')
        if clean_cache and not isinstance(clean_cache, str):
            raise ValueError('dataset.synthetic_clean_cache must be a folder path.')
        if 'add_synthetic_noise' in config['dataset'] and (
            type(config['dataset']['add_synthetic_noise']) is not bool
            or not (clean_cache or online_blur or online_photo)
        ):
            raise ValueError('dataset.add_synthetic_noise requires a boolean and synthetic blurring.')
        photometric = config['dataset'].get('paired_photometric')
        if manifest_only and not (clean_cache or online_blur or online_photo):
            raise ValueError(
                'Manifest-only training requires a clean cache, online blurring, or always-on photometric reblurring.'
            )
        if photometric is not None:
            if (
                not (clean_cache or online_photo)
                or config.get('synthetic', {}).get('boundary') != 'replicate'
            ):
                raise ValueError(
                    'Paired photometric requires C4 synthetic training and replicate convolution.'
                )
            factors = {'brightness', 'contrast', 'saturation'}
            if not isinstance(photometric, dict) or set(photometric) != factors | {'probability'}:
                raise ValueError(
                    'Specify a photometric probability and brightness, contrast, and saturation ranges.'
                )
            probability = photometric['probability']
            if type(probability) not in (int, float) or not 0 <= probability <= 1:
                raise ValueError('Photometric probability must be between 0 and 1.')
            for factor in factors:
                limits = photometric[factor]
                if (
                    not isinstance(limits, list)
                    or len(limits) != 2
                    or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in limits)
                    or not 0 < limits[0] <= limits[1]
                ):
                    raise ValueError('Photometric ranges must be positive and ordered.')

        include_aligned = config['dataset'].get('include_aligned_synthetic', False)
        if type(include_aligned) is not bool:
            raise ValueError('dataset.include_aligned_synthetic must be true or false.')
        if include_aligned and (
            'synthetic' not in sources
            or 'original' not in sources
            or config['dataset'].get('rotation_count', 1) != 4
            or (mode == 'final' and not online_photo)
            or config.get('synthetic', {}).get('exclude_original_identity', False)
        ):
            raise ValueError(
                'Aligned synthetic inclusion requires a full C4 synthetic pool with original pairs.'
            )

        rb = training.get('reblur_weight', 0)
        if not isinstance(rb, (int, float)) or not math.isfinite(rb) or rb < 0:
            raise ValueError('Reblur weight must be finite and nonnegative.')
        reblur_target = training.get('reblur_target')
        if (rb or reblur_target is not None) and reblur_target != 'restored_gt':
            raise ValueError('Reblur training requires the restored GT target.')
        gt_reblur_path = training.get('gt_reblur_kernel_path')
        if gt_reblur_path is not None and (
            not isinstance(gt_reblur_path, str)
            or not gt_reblur_path.strip()
            or not rb
            or reblur_target != 'restored_gt'
            or name != 'kamid'
            or not resolve(gt_reblur_path).is_file()
        ):
            raise ValueError(
                'A GT reblur kernel path must point to a kernel bank for active KAMID GT reblur.'
            )

        if rb:
            args = config['model']['args']
            kernel_input = args.get('kernel_input', 'assigned')
            if name != 'kamid' or (kernel_input not in ('assigned', 'mean') and gt_reblur_path is None):
                raise ValueError('Reblur requires a fixed kernel for the loss calculation.')

        adaptive = training.get('adaptive_reblur')
        if adaptive:
            if adaptive.get('method') != 'vqgan_gradient_ratio' or rb != 1:
                raise ValueError('Adaptive reblur requires a fixed kernel and reblur_weight=1.')
            for key in ('epsilon', 'max_weight', 'scale'):
                if (
                    not isinstance(adaptive.get(key), (int, float))
                    or not math.isfinite(adaptive[key])
                    or adaptive[key] <= 0
                ):
                    raise ValueError(f'Invalid adaptive reblur {key}.')

        if training.get('freeze_backbone'):
            raise ValueError('Restoration training requires an unfrozen backbone.')
        if training.get('validate_initial') and mode != 'split':
            raise ValueError('Initial validation requires split training.')
        es = training.get('early_stopping')
        if es:
            if not ema_decay:
                raise ValueError('Early stopping requires EMA.')
            expected_monitor = 'validation.psnr' if mode == 'split' else 'div2k1000.psnr'
            if es.get('monitor') != expected_monitor:
                raise ValueError(f'Early stopping for {mode} training requires {expected_monitor}.')
            if type(es.get('min_updates')) is not int or es['min_updates'] < 0:
                raise ValueError('early_stopping.min_updates must be a nonnegative integer.')
            if type(es.get('patience_updates')) is not int or es['patience_updates'] < 1:
                raise ValueError('early_stopping.patience_updates must be a positive integer.')
            start = es.get('start_updates', 0)
            if type(start) is not int or not 0 <= start <= es['min_updates']:
                raise ValueError('Invalid early stopping observation start.')
            if (
                es['min_updates'] > training['iterations']
                or not isinstance(es.get('min_delta'), (int, float))
                or not math.isfinite(es['min_delta'])
                or es['min_delta'] < 0
            ):
                raise ValueError('Invalid early stopping threshold or minimum budget.')

        for key in ('lr', 'grad_clip'):
            if not math.isfinite(training[key]) or training[key] <= 0:
                raise ValueError(f'Invalid {key}.')
        if not math.isfinite(training['weight_decay']) or training['weight_decay'] < 0:
            raise ValueError('Invalid weight decay.')
        if len(training['betas']) != 2 or any(not 0 <= b < 1 for b in training['betas']):
            raise ValueError('Invalid AdamW betas.')
        if type(config['dataset']['crop_size']) is not int or config['dataset']['crop_size'] < 16:
            raise ValueError('crop_size must be an integer >= 16.')
        if any(type(n) is not int or n < 1 or n > training['iterations'] for n in training['milestones']):
            raise ValueError('Checkpoint milestones must be within the training budget.')
    return without_unused_clean_blur_cache(config)
