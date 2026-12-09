import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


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
