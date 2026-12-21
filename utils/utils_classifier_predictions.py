import csv
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from datasets.classifier_datasets import read_rgb, to_input
from utils.utils_checkpoint import load_classifier_checkpoint
from utils.utils_io import resolve, run_output_dir, save_json, sha256, write_csv


@contextmanager
def prediction_lock(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.prediction.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def prediction_signature(weights_path, paths):
    paths = [resolve(path).resolve() for path in paths]
    if len({path.name for path in paths}) != len(paths):
        raise ValueError('Classifier prediction inputs must have unique filenames.')
    return {
        'format': 'classifier_full_image_probabilities_v1',
        'weights_sha256': sha256(resolve(weights_path)),
        'preprocessing': 'RGB; float32/255; ImageNet mean/std; full image; no resize',
        'inputs_sha256': {path.name: sha256(path) for path in sorted(paths)},
    }


def read_prediction_probabilities(path, ids, id_column):
    try:
        with Path(path).open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len(ids) or len({row[id_column] for row in rows}) != len(rows):
            return None
        by_id = {row[id_column]: row for row in rows}
        if set(by_id) != set(ids):
            return None
        num_classes = len([key for key in rows[0] if key.startswith('p_')])
        if num_classes not in (5, 20):
            return None
        result = torch.tensor(
            [[float(by_id[key][f'p_{i}']) for i in range(num_classes)] for key in ids], dtype=torch.float32
        )
        if not torch.isfinite(result).all() or (result < 0).any() or (result > 1).any():
            return None
        if not torch.allclose(result.sum(1), torch.ones(len(ids)), atol=1e-6, rtol=1e-5):
            return None
        return result
    except (OSError, KeyError, ValueError, TypeError):
        return None


def load_prediction_cache(csv_path, metadata_path, signature, ids, id_column):
    try:
        metadata = json.loads(Path(metadata_path).read_text())
        expected = {**signature, 'predictions_sha256': sha256(csv_path)}
        if metadata.get('prediction_cache') != expected:
            return None
        probabilities = read_prediction_probabilities(csv_path, ids, id_column)
        if probabilities is not None:
            print(f'[Classifier cache HIT] {csv_path}', flush=True)
        return probabilities
    except (OSError, ValueError, TypeError):
        return None


def save_prediction_metadata(metadata_path, csv_path, signature, metadata=None):
    if metadata is None:
        try:
            metadata = json.loads(Path(metadata_path).read_text())
        except (OSError, ValueError):
            metadata = {}

    save_json(
        metadata_path,
        {
            **metadata,
            'prediction_cache': {
                **signature,
                'predictions_sha256': sha256(csv_path),
            },
        },
    )


def _image_probabilities(model, image, device, description):
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        logits = model(to_input(image).unsqueeze(0).to(device))[0].float().cpu()
    if logits.shape not in ((5,), (20,)) or not torch.isfinite(logits).all():
        raise ValueError(f'Invalid {description}')
    return logits.softmax(0)


@torch.inference_mode()
def infer_image_probabilities(weights_path, paths, device, model=None):
    if model is None:
        model, _ = load_classifier_checkpoint(resolve(weights_path), device)
    model.eval()
    probabilities = []
    for path in paths:
        probabilities.append(
            _image_probabilities(model, read_rgb(path), device, f'classifier logits: {path}')
        )
    return torch.stack(probabilities)


def validation_kernel_predictions(
    weights_path, records, device, model=None, expected_weights_sha256=None, cache_name='validation'
):
    if not records:
        return {}
    weights_path = resolve(weights_path)
    paths = [resolve(row['lq_path']) for row in records]
    ids = [row['image_id'] for row in records]
    signature = prediction_signature(weights_path, paths)
    if expected_weights_sha256 is not None and signature['weights_sha256'] != expected_weights_sha256:
        raise ValueError('Classifier weights changed after loading the model.')
    folders = []
    if weights_path.stem in ('best', 'best_c4'):
        folders.append(weights_path.parent / cache_name)
    folders.append(run_output_dir(weights_path.parent, f'{cache_name}_{weights_path.stem}'))
    with prediction_lock(folders[-1]):
        for folder in folders:
            cached = load_prediction_cache(
                folder / 'predictions.csv', folder / 'checkpoint.json', signature, ids, 'image_id'
            )
            if cached is not None:
                return dict(zip(ids, cached.argmax(1).tolist()))

        print('[Classifier cache MISS] Computing full-image validation predictions.', flush=True)
        probabilities = infer_image_probabilities(weights_path, paths, device, model)
        if prediction_signature(weights_path, paths) != signature:
            raise RuntimeError('Classifier weights or input images changed during prediction.')
        for folder in folders:
            existing = read_prediction_probabilities(folder / 'predictions.csv', ids, 'image_id')
            if (
                existing is not None
                and torch.allclose(existing, probabilities, rtol=1e-5, atol=1e-7)
                and torch.equal(existing.argmax(1), probabilities.argmax(1))
            ):
                save_prediction_metadata(folder / 'checkpoint.json', folder / 'predictions.csv', signature)
                print(f'[Classifier cache verified] {folder / "predictions.csv"}', flush=True)
                return dict(zip(ids, existing.argmax(1).tolist()))

        folder = folders[-1]
        folder.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                'image_id': key,
                'predicted_cluster_id': int(p.argmax()),
                **{f'p_{i}': value for i, value in enumerate(p.tolist())},
            }
            for key, p in zip(ids, probabilities)
        ]
        write_csv(folder / 'predictions.csv', rows)
        save_prediction_metadata(folder / 'checkpoint.json', folder / 'predictions.csv', signature)
        print(f'[Classifier cache saved] {folder / "predictions.csv"}', flush=True)
        return dict(zip(ids, probabilities.argmax(1).tolist()))


@torch.inference_mode()
def infer_stitched_probabilities(weights_path, image_groups, device, model=None):
    if model is None:
        model, _ = load_classifier_checkpoint(resolve(weights_path), device)
    model.eval()
    probabilities = []
    for prefix, paths in sorted(image_groups.items()):
        images = [read_rgb(path) for path in sorted(paths)]
        if len({image.shape for image in images}) != 1:
            raise ValueError(f'Stitched quadrants must have equal sizes: {prefix}')
        image = np.concatenate(
            (np.concatenate(images[:2], axis=1), np.concatenate(images[2:], axis=1)), axis=0
        )
        probabilities.append(
            _image_probabilities(model, image, device, f'stitched classifier logits: {prefix}')
        )
    return torch.stack(probabilities)
