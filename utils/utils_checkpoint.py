from pathlib import Path


def prepare_checkpoint_dir(result_dir, config=None):
    checkpoint_dir = Path(result_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if config is not None:
        config.setdefault("trainer", {})["checkpoint_dir"] = str(checkpoint_dir)

    return checkpoint_dir


def get_checkpoint_path(result_dir, name):
    return Path(result_dir) / "checkpoints" / name


def get_latest_checkpoint_path(result_dir):
    return get_checkpoint_path(result_dir, "latest.pth")


def get_best_checkpoint_path(result_dir):
    return get_checkpoint_path(result_dir, "best.pth")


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

    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'kernel_classifier_v1':
        raise ValueError('Expected a checkpoint produced by train_classifier.py.')
    config = checkpoint['config']['model']
    model = KernelClassifier(
        num_classes=config['num_classes'],
        freeze_bn_stats=config['freeze_bn_stats'],
    )
    load_classifier_state(model, checkpoint['model'])
    return model.to(device).eval(), checkpoint


def save_checkpoint(path, value):
    import torch

    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def load_pretrained_backbone(model, path):
    import torch
    from utils.utils_io import resolve, sha256

    path = resolve(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint['params']
    expected = model.backbone.state_dict()
    missing = set(expected) - set(state)
    modulation = {key for key in expected if '.adaln1.' in key or '.adaln2.' in key}
    if missing != modulation or set(state) - set(expected):
        raise ValueError('Pretrained backbone keys do not match this architecture.')
    if any(state[key].shape != expected[key].shape for key in state):
        raise ValueError('Pretrained backbone tensor shapes do not match.')
    model.backbone.load_state_dict(state, strict=not modulation)
    return {'path': str(path), 'sha256': sha256(path)}


def load_deblur_checkpoint(path, device):
    import torch
    from builds.build_model import build_deblur_model
    from utils.utils_io import resolve

    checkpoint = torch.load(resolve(path), map_location='cpu', weights_only=True)
    if checkpoint.get('format') != 'kamid_deblur_v1':
        raise ValueError('Expected a checkpoint produced by train_deblur.py.')
    model = build_deblur_model(checkpoint['config'])
    model.load_state_dict(checkpoint['model'])
    return model.to(device).eval(), checkpoint


def load_deblur_classifier(config, device, expected=None):
    from utils.utils_io import resolve, sha256

    path = resolve(config['kernel']['classifier_weights'])
    digest = sha256(path)
    if expected is not None and digest != expected['sha256']:
        raise ValueError('Classifier weights changed since restoration training.')
    model, checkpoint = load_classifier_checkpoint(path, device)
    if checkpoint['provenance']['assignments_sha256'] != sha256(resolve(config['dataset']['assignments'])):
        raise ValueError('Classifier uses a different split or class indexing.')
    model.requires_grad_(False)
    return model, {'path': str(path), 'sha256': digest}
