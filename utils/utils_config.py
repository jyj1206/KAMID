from pathlib import Path
from copy import deepcopy
from datetime import datetime
import re
import yaml

from .utils_io import resolve

CLASSIFIER_MODES = ("original", "original_plus_synthetic")


def load_config(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def save_config(config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)


def normalize_config(config):
    config = deepcopy(config or {})

    experiment_cfg = config.setdefault("experiment", {})
    experiment_cfg.setdefault("name", "experiment")
    experiment_cfg.setdefault("result_root", "results")
    experiment_cfg.pop("run_prefix", None)
    experiment_cfg.pop("run_dir", None)

    runtime_cfg = config.setdefault("runtime", {})

    if runtime_cfg.get("seed") in ("None", "none", ""):
        runtime_cfg["seed"] = None

    runtime_cfg.setdefault("seed", None)
    runtime_cfg.setdefault("device", "cuda")
    runtime_cfg.setdefault("gpu_ids", None)

    distributed_cfg = runtime_cfg.setdefault("distributed", {})
    distributed_cfg.setdefault("enabled", False)
    distributed_cfg.setdefault("backend", "nccl")
    distributed_cfg.pop("nproc_per_node", None)

    dataset_cfg = config.setdefault("dataset", {})
    dataset_cfg.setdefault("val_ratio", 0.1)
    dataset_cfg.setdefault("train", {})
    dataset_cfg.setdefault("validation", {})
    dataset_cfg.setdefault("test", {})

    model_cfg = config.setdefault("model", {})
    model_cfg.setdefault("name", "model")
    model_cfg.setdefault("args", {})

    trainer_cfg = config.setdefault("trainer", {})
    trainer_cfg.setdefault("resume", None)

    return config


def create_result_dir(config, timestamp=None):
    config = normalize_config(config)
    experiment_cfg = config["experiment"]

    experiment_name = _slugify(experiment_cfg.get("name", "experiment"))
    dataset_name = _slugify(_get_dataset_name(config))
    timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")

    result_name = f"result_{experiment_name}_{dataset_name}_{timestamp}"
    result_root = Path(experiment_cfg.get("result_root", "results"))
    result_dir = result_root / result_name

    suffix = 1

    while result_dir.exists():
        result_dir = result_root / f"{result_name}_{suffix:03d}"
        suffix += 1

    result_dir.mkdir(parents=True, exist_ok=False)

    return result_dir


def load_train_config(config_path, resume=None):
    config_path = Path(config_path)
    resume = Path(resume) if resume else None

    if resume and not resume.exists():
        raise FileNotFoundError(f"Resume path does not exist: {resume}")

    if resume and resume.is_dir():
        resume_config_path = resume / "config.yaml"

        if not resume_config_path.exists():
            raise FileNotFoundError(
                f"Resume config does not exist: {resume_config_path}"
            )

        config = normalize_config(load_config(resume_config_path))
        result_dir = resume

    else:
        config = normalize_config(load_config(config_path))
        result_dir = None

    if resume:
        config.setdefault("trainer", {})["resume"] = str(resume)

    return config, result_dir


def prepare_result_dir(config, result_dir=None):
    from utils.utils_dist import broadcast_object, is_main_process

    if result_dir is None and is_main_process():
        result_dir = create_result_dir(config)

    result_dir = Path(broadcast_object(str(result_dir)))

    config.setdefault("experiment", {})["result_dir"] = str(result_dir)
    config["experiment"].pop("run_dir", None)

    return result_dir


def save_result_config(config, result_dir):
    from utils.utils_dist import barrier, is_main_process

    if is_main_process():
        save_config(config, Path(result_dir) / "config.yaml")

    barrier()


def _get_dataset_name(config):
    dataset_cfg = config.get("dataset", {})

    if isinstance(dataset_cfg.get("name"), str):
        return dataset_cfg["name"]

    train_cfg = dataset_cfg.get("train", {})

    if isinstance(train_cfg, dict):
        if train_cfg.get("name"):
            return train_cfg["name"]

        if train_cfg.get("root"):
            return Path(train_cfg["root"]).name

    return "dataset"


def _slugify(value):
    value = str(value).strip()
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value)
    value = value.strip("._-")

    return value or "unknown"


def read_classifier_config(path):
    config = load_config(resolve(path))
    if config['model']['num_classes'] != 5:
        raise ValueError('This experiment requires five fixed kernel classes.')
    t = config['training']
    if type(t['batch_size']) is not int or t['batch_size'] <= 0:
        raise ValueError('batch_size must be a positive integer.')
    if t['mode'] not in CLASSIFIER_MODES:
        raise ValueError(f'Unknown classifier mode: {t["mode"]}')
    if type(t['epochs']) is not int or t['epochs'] < 1:
        raise ValueError('epochs must be a positive integer.')
    if not 0 < t['min_lr_ratio'] <= 1 or not 0 < t['warmup_start_ratio'] <= 1:
        raise ValueError('LR ratios must be in (0, 1].')
    if t['warmup_updates'] < 0:
        raise ValueError('Invalid warm-up interval.')
    if type(t['validate_every_epochs']) is not int or t['validate_every_epochs'] < 1:
        raise ValueError('validate_every_epochs must be a positive integer.')
    if min(t['backbone_lr'], t['head_lr']) <= 0 or t['weight_decay'] < 0:
        raise ValueError('Invalid optimizer settings.')
    if config['dataset']['crop_size'] < 1 or config['dataset']['crop_border'] < 0:
        raise ValueError('Invalid crop settings.')
    return config


def read_deblur_config(path):
    import math

    config = load_config(resolve(path))
    name = config['model']['name']
    if name not in ('kamir', 'nafnet', 'wiener'):
        raise ValueError('model.name must be kamir, nafnet or wiener.')
    if name in ('kamir', 'wiener') and not config.get('kernel'):
        raise ValueError('A kernel pool and classifier checkpoint are required.')
    if name != 'wiener' and config['model']['initialization'] not in ('pretrained', 'scratch'):
        raise ValueError('initialization must be pretrained or scratch.')
    if config['runtime']['num_workers'] < 0 or config['runtime']['num_threads'] < 1:
        raise ValueError('Invalid worker or thread count.')

    training = config.get('training')
    if training:
        if name == 'wiener':
            raise ValueError('Wiener filtering does not use gradient-based training.')
        mode = training.get('mode', 'split')
        if mode not in ('split', 'final'):
            raise ValueError('training.mode must be split or final.')
        keys = ('iterations', 'batch_size', 'save_every', 'log_every')
        if mode == 'split':
            keys += ('validate_every',)
        elif training.get('validate_every') is not None:
            raise ValueError('Final training does not run validation; omit validate_every or set it to null.')
        for key in keys:
            if type(training[key]) is not int or training[key] < 1:
                raise ValueError(f'training.{key} must be a positive integer.')
        sources = config['dataset']['sources']
        if not isinstance(sources, list) or not sources or any(source not in ('original', 'synthetic', 'div2k') for source in sources):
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
        if training['optimizer'] != 'adamw' or training['scheduler'] != 'constant':
            raise ValueError('Deblur experiments use AdamW with a constant LR.')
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
    return config
