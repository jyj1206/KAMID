from copy import deepcopy

from .utils_baselines import BASELINES
from .utils_io import ROOT, normalize_classifier_paths, resolve

DEBLUR_CONFIG_ROOT = ROOT / 'config/deblur'
DEBLUR_RESULTS_ROOT = ROOT / 'results/deblur'
DEFAULT_DEBLUR_CONFIG = 'config/deblur/kamid_l1_ssim_fft.yaml'


def named_deblur_result(directory):
    directory = resolve(directory)
    if directory.is_relative_to(DEBLUR_RESULTS_ROOT):
        relative = directory.relative_to(DEBLUR_RESULTS_ROOT)
        if (DEBLUR_CONFIG_ROOT / relative).with_suffix('.yaml').is_file():
            return directory
    return None


def normalize_legacy_checkpoint_recipe(config):
    """Read checkpoints saved before the optional kernel CNN was retired."""
    result = normalize_classifier_paths(deepcopy(config))
    args = result.get('model', {}).get('args', {})
    training = result.get('training', {})
    if (
        args.pop('refinement', False)
        or training.get('additional_kernel_refinement_weight', 0)
        or (training.get('reblur_target') == 'kernel_refinement' and training.get('reblur_weight', 0))
    ):
        raise ValueError('This checkpoint uses the archived kernel CNN implementation.')
    for name in ('refinement_width', 'refinement_kind', 'refinement_constraint'):
        args.pop(name, None)
    training.pop('additional_kernel_refinement_weight', None)
    if training.get('reblur_target') == 'kernel_refinement':
        training.pop('reblur_target')
    if training.get('reblur_weight', 0) and training.get('reblur_target') != 'restored_gt':
        raise ValueError('This checkpoint uses an archived auxiliary loss.')
    return result


def comparison_artifact_location(config, checkpoint, tta):
    experiment = config['experiment']
    baseline = baseline_artifact_name(config, checkpoint)
    if baseline is None and experiment.get('artifact_layout') != 'split_tta':
        return None
    variant = {'c4': 'tta', 'none': 'no_tta'}[tta]
    if baseline is not None:
        return DEBLUR_RESULTS_ROOT / 'baselines' / baseline / variant, baseline
    if checkpoint is None or checkpoint.get('update') is None:
        raise ValueError('The split TTA layout requires a checkpoint with a recorded iteration.')
    directory = resolve(experiment['output_dir'])
    if not directory.is_relative_to(DEBLUR_RESULTS_ROOT):
        raise ValueError('The split TTA layout requires experiment.output_dir under results/deblur.')
    kind = checkpoint.get('model_weights') or 'step'
    return directory / variant, f'{directory.name}_{kind}{checkpoint["update"]}'


def baseline_artifact_name(config, checkpoint):
    if checkpoint is not None:
        return None
    model = config['model']
    if model['name'] in BASELINES:
        return model['name']
    return None


def comparison_run_dir(directory, name, run_name):
    return ROOT / 'runs' / directory.relative_to(ROOT / 'results') / name / run_name


def load_inference_source(weights, config_path):
    from builds.build_model import build_deblur_model

    from .utils_checkpoint import load_deblur_checkpoint
    from .utils_config import read_deblur_config
    from .utils_deblur import set_pooling

    recipe = read_deblur_config(config_path) if config_path else None
    if recipe and recipe['model']['name'] in BASELINES:
        return build_deblur_model(recipe), None, recipe, None, None

    if recipe:
        training = recipe.get('training')
        if training:
            filename = 'best_div2k.pt' if training.get('mode') == 'final' else 'best.pt'
            weights = resolve(recipe['experiment']['output_dir']) / filename
        else:
            weights = recipe['inference']['weights']

    weights = resolve(weights)
    model, checkpoint = load_deblur_checkpoint(weights, 'cpu')
    config = deepcopy(checkpoint['config'])
    if recipe:
        if recipe['model'] != config['model']:
            raise ValueError('Model settings differ from the checkpoint.')
        if (recipe.get('kernel') or {}).get('path') != (config.get('kernel') or {}).get('path'):
            raise ValueError('Kernel bank differs from the checkpoint.')
        for key in ('inference', 'runtime', 'validation', 'experiment'):
            if key in recipe:
                config[key] = recipe[key]

    directory = named_deblur_result(weights.parent)
    if directory:
        config['experiment'].update(output_dir=str(directory), artifact_layout='split_tta')
        config['inference'] = {
            'weights': str(weights),
            'selection': 'classifier',
            'tta': 'none',
            **config.get('inference', {}),
        }

    options = config.get('inference', {})
    if options.get('pooling'):
        set_pooling(model, options['pooling'], config['model']['args'].get('train_size', 256))
    return model, checkpoint, config, weights, None
