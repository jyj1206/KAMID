"""Initialization, trainable scopes and resumable stopping for controlled ablations."""

import math

import torch

from .utils_io import resolve, sha256


class EarlyStopping:
    def __init__(self, options, state=None):
        self.options = dict(options)
        self.significant_best = None
        self.last_improvement_update = None
        self.stopped = False
        self.last_update = None

        if state is not None:
            if state['options'] != self.options:
                raise ValueError('Early stopping settings changed on resume.')
            for key in ('significant_best', 'last_improvement_update', 'stopped', 'last_update'):
                setattr(self, key, state[key])

    def observe(self, score, update):
        if not math.isfinite(score):
            raise ValueError('Early stopping requires a finite validation score.')
        if self.last_update is not None and update < self.last_update:
            raise ValueError('Validation updates must be monotonic.')
        self.last_update = update
        start = self.options.get('start_updates', 0)
        if update < start:
            self.significant_best = (
                float(score) if self.significant_best is None else max(self.significant_best, float(score))
            )
            return False
        if start and self.last_improvement_update is None:
            self.significant_best = (
                float(score) if self.significant_best is None else max(self.significant_best, float(score))
            )
            self.last_improvement_update = update
        elif self.significant_best is None or (
            score > self.significant_best and score >= self.significant_best + self.options['min_delta']
        ):
            self.significant_best = float(score)
            self.last_improvement_update = update

        self.stopped = (
            update >= self.options['min_updates']
            and update - self.last_improvement_update >= self.options['patience_updates']
        )
        return self.stopped

    def state_dict(self):
        return {
            key: getattr(self, key)
            for key in ('options', 'significant_best', 'last_improvement_update', 'stopped', 'last_update')
        }


def replay_early_stopping(options, validation):
    stopper = EarlyStopping(options)
    for record in validation:
        if stopper.observe(record['psnr'], record['update']):
            break
    return stopper


def allows_stopping_extension(previous, options):
    if not previous or not options:
        return False
    old = dict(previous)
    start = old.pop('start_updates', 0)
    patience = old.get('patience_updates', 0)
    min_delta = old.get('min_delta', -1)
    minimum = old['min_updates']
    old['min_updates'] = options['min_updates']
    old['patience_updates'] = options['patience_updates']
    old['min_delta'] = options['min_delta']
    return (
        old == options
        and start in (0, options['min_updates'])
        and 0 <= minimum <= options['min_updates']
        and 0 < patience <= options['patience_updates']
        and 0 <= options['min_delta'] <= min_delta
    )


def initialize_from_snapshot(model, path):
    path = resolve(path)
    snapshot = torch.load(path, map_location='cpu', weights_only=True)
    if snapshot.get('format') != 'kamid_ablation_init_v1':
        raise ValueError('Expected a controlled-ablation initialization snapshot.')
    source = snapshot['model']
    target = model.state_dict()
    missing = set(target) - set(source)
    allowed = lambda key: (
        key.startswith('kernel_encoder.')
        or '.adaln1.' in key
        or '.adaln2.' in key
        or key == 'constant_kernel'
    )
    if any(not allowed(key) for key in missing):
        raise ValueError('Initialization snapshot does not cover the full backbone.')
    for key in set(target) & set(source):
        if target[key].shape != source[key].shape:
            raise ValueError(f'Initialization tensor shape differs: {key}')
        target[key] = source[key]

    model.load_state_dict(target)
    return {
        'path': str(path),
        'sha256': sha256(path),
        'kind': snapshot['kind'],
        'source': snapshot.get('source'),
        'source_update': snapshot.get('source_update'),
    }


def parameter_summary(model):
    return {
        'total_parameters': sum(p.numel() for p in model.parameters()),
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'trainable_names': [name for name, p in model.named_parameters() if p.requires_grad],
        'freeze_backbone': False,
    }
