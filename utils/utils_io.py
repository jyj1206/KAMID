import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


_CLASSIFIER_LAYOUTS = {
    ('full_replicate_41x41_c4', '15k_b32'): 'full_replicate_41x41_20class',
    ('full_replicate_41x41_5class', '20k_b20'): 'full_replicate_41x41_5class',
}


def canonical_classifier_path(path):
    path = Path(path)
    relative = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    if relative.parts[:2] not in {
        ('results', 'kernel_classifier'),
        ('runs', 'kernel_classifier'),
        ('tensorboard', 'classifier'),
    }:
        return path
    name = _CLASSIFIER_LAYOUTS.get(relative.parts[2:4])
    if name is None:
        return path
    canonical = Path(*relative.parts[:2], name, *relative.parts[4:])
    return ROOT / canonical if path.is_absolute() else canonical


def resolve(path):
    path = Path(path)
    absolute = path if path.is_absolute() else ROOT / path
    canonical = canonical_classifier_path(absolute)
    if canonical != absolute and not canonical.exists() and absolute.exists():
        return absolute
    return canonical


def normalize_classifier_paths(config):
    result = dict(config)
    for section, field in (('experiment', 'output_dir'), ('kernel', 'classifier_weights')):
        settings = config.get(section, {})
        if path := settings.get(field):
            result[section] = {**settings, field: str(canonical_classifier_path(path))}
    return result


def normalize_classifier_metadata(metadata):
    return {**metadata, 'path': str(resolve(metadata['path']))} if metadata is not None else None


def list_lq_pngs(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"LQ directory not found: {folder}")
    paths = sorted(folder.glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No images found in {folder}")
    return paths


def read_opencv_rgb(path):
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Failed to load image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def run_output_dir(experiment_dir, run_name):
    """Keep test/evaluation outputs under runs, separate from training results."""
    experiment_dir = resolve(experiment_dir).resolve()
    results_root = ROOT / 'results'

    if experiment_dir.is_relative_to(results_root):
        relative = experiment_dir.relative_to(results_root)
    else:
        digest = hashlib.sha256(str(experiment_dir).encode()).hexdigest()[:10]
        relative = Path(f'{experiment_dir.name}_{digest}')
    return ROOT / 'runs' / relative / run_name


def reserve_run_dir(path):
    """Reserve a fresh output directory without overwriting an earlier run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    attempt = 1

    while True:
        candidate = path if attempt == 1 else path.with_name(f'{path.name}_{attempt}')
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            attempt += 1


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_rgb(path, image):
    import numpy as np
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = image.detach().float().cpu()

    if pixels.ndim == 4:
        if pixels.shape[0] != 1:
            raise ValueError('Expected a single RGB image.')
        pixels = pixels[0]

    if pixels.ndim != 3 or pixels.shape[0] != 3 or not pixels.isfinite().all():
        raise ValueError('Expected a finite RGB tensor.')
    pixels = pixels.clamp(0, 1).permute(1, 2, 0).numpy()
    pixels = np.floor(pixels * 255 + 0.5).astype(np.uint8)
    temporary = path.with_suffix('.tmp')
    Image.fromarray(pixels).save(temporary, format='PNG')
    temporary.replace(path)
