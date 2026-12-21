import json
from collections import Counter

import torch

from datasets.paired_image_datasets import PairedImageDataset
from utils.utils_deblur import restore
from utils.utils_io import resolve, save_json, sha256
from utils.utils_metric import metrics_from_images
from utils.utils_transforms import get_transforms

MANIFEST = 'data/synthetic/div2k_validation_full20/manifest.json'
INTERVAL = 5000


class Div2KValidation:
    def __init__(self, manifest_path, kernel_path, output, history):
        path = resolve(manifest_path).resolve()
        manifest = json.loads(path.read_text())
        options = manifest['settings']
        if options['source_split'] != 'div2k_validation' or options['kernels_sha256'] != sha256(
            resolve(kernel_path)
        ):
            raise ValueError('External validation must use the same Full NNLS kernel bank.')
        self.manifest_sha256 = sha256(path)
        self.history = history.setdefault('validation_div2k', [])
        if any(row['manifest_sha256'] != self.manifest_sha256 for row in self.history):
            raise ValueError('DIV2K validation dataset changed during the experiment.')
        self.output = output / 'validation_div2k' / 'summary.json'
        self.records = []
        groups = {}
        for item in manifest['images']:
            image_id, family, rotation = item['image_id'], item['cluster_id'], item['rotation_id']
            class_id = 4 * family + rotation
            lq = (path.parent / item['lq_path']).resolve()
            if (
                not 0 <= family < 5
                or not 0 <= rotation < 4
                or not lq.is_relative_to(path.parent)
                or not lq.is_file()
                or not resolve(item['hq_path']).is_file()
            ):
                raise ValueError(f'Invalid external validation pair: {item}')
            groups.setdefault(image_id, []).append(class_id)
            self.records.append(
                {'image_id': image_id, 'cluster_id': class_id, 'hq_path': item['hq_path'], 'lq_path': str(lq)}
            )
        if len(groups) != 50 or any(sorted(classes) != list(range(20)) for classes in groups.values()):
            raise ValueError('Expected 50 external HQs with exactly 20 classes each.')

        self.dataset = PairedImageDataset(records=self.records, transform=get_transforms('validation'))

    @torch.inference_mode()
    def evaluate(self, model, kernels, device, update, size_padding, logger):
        model.eval()
        totals = Counter()
        for index, row in enumerate(self.records):
            sample = self.dataset[index]
            inputs = sample['lq'].unsqueeze(0).to(device)
            target = sample['hq'].unsqueeze(0).to(device)
            cluster = row['cluster_id']
            kernel = kernels[cluster : cluster + 1] if kernels is not None else None
            restored = restore(model, inputs, kernel, size_padding=size_padding).float()
            if not torch.isfinite(restored).all():
                raise RuntimeError('Non-finite DIV2K validation image.')
            totals.update(metrics_from_images(restored.clamp(0, 1), target))

        count = len(self.records)
        metrics = {key: totals[key] / count for key in ('psnr', 'ssim')}
        logger.scalars('div2k1000', metrics, update)
        self.history.append(
            {
                'update': update,
                'manifest_sha256': self.manifest_sha256,
                'sets': {'1000': metrics},
                'model_weights': 'ema',
                'selection': 'oracle' if kernels is not None else 'unconditioned',
                'size_padding': size_padding,
            }
        )
        scores = [row['sets']['1000'] | {'update': row['update']} for row in self.history]
        best = max(scores, key=lambda row: (row['psnr'], row['ssim']))
        save_json(self.output, {'latest': self.history[-1], 'best': {'1000': best}, 'checkpoint_set': count})
        return metrics, best['update'] == update
