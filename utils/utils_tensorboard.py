import atexit
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from utils.utils_io import ROOT, resolve
from utils.utils_metric import metrics_from_images


def default_run_name(task, output_dir):
    output_dir = Path(output_dir).resolve()
    parent = ROOT / 'results' / {'classifier': 'kernel_classifier', 'deblur': 'deblur'}[task]
    if output_dir.is_relative_to(parent):
        relative = output_dir.relative_to(parent)
        return str(relative) if str(relative) != '.' else 'default'
    digest = hashlib.sha256(str(output_dir).encode()).hexdigest()[:10]
    return f'{output_dir.name}_{digest}'


class TrainingLogger:
    def __init__(self, task, output_dir, log_root='tensorboard', resume_step=None, enabled=True):
        self.task = task
        self.writer = None
        self.needs_history = False
        self.log_dir = resolve(log_root) / task / default_run_name(task, output_dir)
        if not enabled:
            return
        from torch.utils.tensorboard import SummaryWriter

        existing = any(self.log_dir.glob('events.out.tfevents.*'))
        if existing and resume_step is None:
            raise FileExistsError(f'TensorBoard run already exists: {self.log_dir}. Resume or use a new --tensorboard-dir.')
        self.needs_history = resume_step is not None and not existing
        self.writer = SummaryWriter(
            log_dir=str(self.log_dir), flush_secs=15,
            purge_step=resume_step + 1 if resume_step is not None else None,
        )
        atexit.register(self.close)
        print(f'TensorBoard: {self.log_dir}', flush=True)
        if task == 'classifier':
            description = 'Train: random crops, epoch averages. Val: full images, pseudo cluster labels. Accuracy is a fraction (0..1).'
            layout = {'Classifier': {
                'Cross entropy': ['Multiline', ['train/loss', 'val/loss']],
                'Accuracy': ['Multiline', ['train/accuracy', 'val/accuracy']],
            }}
        else:
            description = (
                'Train loss: average over the logging interval. Train PSNR/SSIM: '
                'the current random-crop minibatch at each logging update, measured before the optimizer update, '
                'excluding padded pixels. Val: mean of full-image metrics. L1 uses raw output; '
                'PSNR/SSIM use clamped [0,1] output. Grids are thumbnails; metrics use original pixels.'
            )
            layout = {'Restoration': {
                'L1 loss': ['Multiline', ['train/loss', 'val/loss']],
                'PSNR': ['Multiline', ['train/psnr', 'val/psnr']],
                'SSIM': ['Multiline', ['train/ssim', 'val/ssim']],
            }}
        self.writer.add_text('run/metric_definitions', description, resume_step or 0)
        self.writer.add_text('run/output_directory', str(Path(output_dir).resolve()), resume_step or 0)
        self.writer.add_custom_scalars(layout)

    def scalars(self, prefix, values, step):
        if self.writer is None:
            return
        for name, value in values.items():
            if value is None:
                continue
            value = float(value)
            if not math.isnan(value):
                self.writer.add_scalar(f'{prefix}/{name}', value, step)

    def image(self, tag, image, step):
        if self.writer is not None:
            self.writer.add_image(tag, np.asarray(image).copy(), step, dataformats='HWC')

    def classifier_validation(self, metrics, step):
        if self.writer is None:
            return
        confusion = np.asarray(metrics['confusion_matrix'], dtype=np.float64)
        true_positive = confusion.diagonal()
        denominator = confusion.sum(0) + confusion.sum(1)
        f1 = np.divide(2 * true_positive, denominator, out=np.zeros_like(true_positive), where=denominator != 0)
        self.scalars('val', {
            'loss': metrics['cross_entropy'], 'accuracy': metrics['accuracy'],
            'macro_f1': f1.mean(),
        }, step)
        self.scalars('val/class_accuracy', {f'kernel_{i}': value for i, value in enumerate(metrics['per_class_accuracy'])}, step)
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(5, 4))
        axis.imshow(confusion, cmap='Blues', vmin=0)
        for target, row in enumerate(confusion):
            for predicted, count in enumerate(row):
                axis.text(predicted, target, str(int(count)), ha='center', va='center')
        axis.set(xticks=range(len(confusion)), yticks=range(len(confusion)),
                 xlabel='Predicted kernel ID', ylabel='Pseudo target kernel ID', title=f'Validation at update {step}')
        figure.tight_layout()
        self.writer.add_figure('val/confusion_matrix', figure, global_step=step, close=True)

    def replay_history(self, history):
        """Import existing scalar history when adding TensorBoard on resume."""
        if not self.needs_history:
            return
        if self.task == 'classifier':
            for row in history.get('epochs', []):
                self.scalars('train', {key: row[key] for key in ('loss', 'accuracy')}, row['update'])
                self.scalars('learning_rate', {key: row.get(key) for key in ('backbone_lr', 'head_lr')}, row['update'])
            for row in history.get('validation', []):
                self.classifier_validation(row, row['update'])
        else:
            for split in ('train', 'validation'):
                for row in history.get(split, []):
                    self.scalars('val' if split == 'validation' else 'train',
                                 {key: row.get(key) for key in ('loss', 'psnr', 'ssim')}, row['update'])
        self.flush()

    def flush(self):
        if self.writer is not None:
            self.writer.flush()

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        atexit.unregister(self.close)


@torch.no_grad()
def training_restoration_metrics(prediction, target, mask):
    """Per-image crop metrics with reflection padding excluded, matching masked L1."""
    rows = []
    for pred, truth, valid in zip(prediction.detach().float(), target, mask):
        points = torch.nonzero(valid.squeeze(0) > 0, as_tuple=False)
        if not len(points):
            raise ValueError('Training crop has no valid pixels.')
        top, left = points.min(0).values.tolist()
        bottom, right = (points.max(0).values + 1).tolist()
        rows.append(metrics_from_images(pred[:, top:bottom, left:right].unsqueeze(0).clamp(0, 1),
                                        truth[:, top:bottom, left:right].unsqueeze(0)))
    means = {key: sum(row[key] for row in rows) / len(rows) for key in ('psnr', 'ssim')}
    return {key: value if math.isfinite(value) else str(value) for key, value in means.items()}


def _font(size):
    try:
        return ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()


def _thumbnail(image):
    if torch.is_tensor(image):
        image = image.detach().float().cpu().squeeze(0).clamp(0, 1)
        image = Image.fromarray((image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    return ImageOps.contain(image.convert('RGB'), (256, 192))


def validation_grid(records, images, title, scores=None):
    """Fixed columns by pseudo kernel label and rows sorted by image ID."""
    groups = [[i for i, r in enumerate(records) if r['cluster_id'] == c] for c in range(5)]
    for group in groups:
        group.sort(key=lambda i: records[i]['image_id'])
    height = max(map(len, groups))
    canvas = Image.new('RGB', (5 * 272, 52 + height * 240), '#20242b')
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), title, fill='white', font=_font(18))
    for column, group in enumerate(groups):
        for row, index in enumerate(group):
            image = _thumbnail(images[index])
            x, y = column * 272 + 8, 52 + row * 240
            canvas.paste(image, (x + (256 - image.width) // 2, y + (192 - image.height) // 2))
            draw.text((x, y + 196), f"{records[index]['image_id']} | Kernel {column}", fill='white', font=_font(14))
            if scores is not None:
                score = scores[index]
                draw.text((x, y + 214), f"PSNR {float(score['psnr']):.2f} | SSIM {score['ssim']:.4f}", fill='#c7cdd6', font=_font(13))
    return canvas


class ValidationGrids:
    def __init__(self, output_dir, records, logger):
        self.folder = Path(output_dir) / 'validation_grids'
        self.records = records
        self.logger = logger
        self.references_logged = False
        self.run_name = Path(output_dir).name

    def save(self, images, scores, summary, step):
        self.folder.mkdir(parents=True, exist_ok=True)
        if not self.references_logged:
            for name, field in (('input', 'lq_path'), ('target', 'hq_path')):
                path = self.folder / f'{name}.png'
                if path.exists():
                    with Image.open(path) as image:
                        grid = image.convert('RGB')
                else:
                    previews = []
                    for record in self.records:
                        with Image.open(record[field]) as image:
                            previews.append(_thumbnail(image))
                    grid = validation_grid(self.records, previews, f'{self.run_name} | {name.upper()} | fixed pseudo-kernel columns')
                    grid.save(path)
                self.logger.image(f'validation/{name}', grid, step)
            self.references_logged = True
        title = f"{self.run_name} | Iteration {step:06d} | PSNR {float(summary['psnr']):.2f} | SSIM {summary['ssim']:.4f}"
        grid = validation_grid(self.records, images, title, scores)
        grid.save(self.folder / f'{step:06d}.png')
        self.logger.image('validation/restored', grid, step)
