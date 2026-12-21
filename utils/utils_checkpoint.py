from pathlib import Path

DEFAULT_STITCHED_CLASSIFIER = (
    'results/kernel_classifier/full_replicate_41x41_20class/resnet18/original_plus_synthetic/best_c4.pt'
)


def load_classifier_state(model, state):
    if 'conv1.weight' in state:
        state = {
            ('head.' + key if key.startswith('fc.') else 'backbone.' + key): value
            for key, value in state.items()
        }

    model.load_state_dict(state)


def load_classifier_checkpoint(path, device):
    import torch

    from models.classifier import KernelClassifier
    from utils.utils_io import resolve

    checkpoint = torch.load(resolve(path), map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'kernel_classifier_v1':
        raise ValueError('Expected a checkpoint produced by train_classifier.py.')
    config = checkpoint['config']['model']
    model = KernelClassifier(
        num_classes=config['num_classes'],
        freeze_bn_stats=config['freeze_bn_stats'],
        backbone=config.get('backbone', 'resnet18'),
    )
    load_classifier_state(model, checkpoint['model'])
    return model.to(device).eval(), checkpoint


def save_checkpoint(path, value):
    import torch

    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def load_deblur_checkpoint(path, device):
    import torch

    from builds.build_model import build_deblur_model
    from utils.utils_io import resolve

    checkpoint = torch.load(resolve(path), map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'kamid_deblur_v1':
        raise ValueError('Expected a checkpoint produced by train_deblur.py.')
    from utils.utils_deblur_experiments import normalize_legacy_checkpoint_recipe

    checkpoint['config'] = normalize_legacy_checkpoint_recipe(checkpoint['config'])
    model = build_deblur_model(checkpoint['config'])
    if checkpoint['config']['model']['name'] == 'kamid':
        ada_keys = {name for name in model.state_dict() if '.adaln' in name}
        saved_ada_keys = {name for name in checkpoint['model'] if '.adaln' in name}
        if ada_keys != saved_ada_keys:
            raise ValueError('Checkpoint AdaLN layers differ from the configured encoder blocks.')
    model.load_state_dict(checkpoint['model'])
    return model.to(device).eval(), checkpoint


def load_deblur_classifier(config, device, expected=None):
    from utils.utils_io import resolve, sha256

    path = resolve(config['kernel']['classifier_weights'])
    digest = sha256(path)
    if expected is not None and digest != expected['sha256']:
        raise ValueError('Classifier weights changed since restoration training.')
    model, checkpoint = load_classifier_checkpoint(path, device)
    if sha256(path) != digest:
        raise ValueError('Classifier weights changed while loading.')
    if checkpoint['provenance']['assignments_sha256'] != sha256(resolve(config['dataset']['assignments'])):
        raise ValueError('Classifier uses a different split or class indexing.')
    model.requires_grad_(False)
    from utils.utils_dataset_records import rotation_count

    if checkpoint['config']['model']['num_classes'] != 5 * rotation_count(config):
        raise ValueError(
            'Classifier class count does not match deblur kernel rotations. C4 needs a 20-class checkpoint.'
        )
    return model, {'path': str(path), 'sha256': digest}
