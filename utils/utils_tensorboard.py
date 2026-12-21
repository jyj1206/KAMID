import atexit
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from utils.utils_io import ROOT, resolve


def default_run_name(task, output_dir):
    output_dir = Path(output_dir).resolve()
    parent = ROOT / 'results' / {'classifier': 'kernel_classifier', 'deblur': 'deblur'}[task]
    if output_dir.is_relative_to(parent):
        relative = output_dir.relative_to(parent)
        return str(relative) if str(relative) != '.' else 'default'
    digest = hashlib.sha256(str(output_dir).encode()).hexdigest()[:10]
    return f'{output_dir.name}_{digest}'


class TrainingLogger:
    def __init__(
        self, task, output_dir, log_root='tensorboard', resume_step=None, enabled=True, *, reset_history=False
    ):
        self.task = task
        self.writer = None
        self.needs_history = False
        self.log_dir = resolve(log_root) / task / default_run_name(task, output_dir)
        if not enabled:
            return
        from torch.utils.tensorboard import SummaryWriter

        existing = any(self.log_dir.glob('events.out.tfevents.*'))
        if existing and resume_step is None:
            raise FileExistsError(
                f'TensorBoard run already exists: {self.log_dir}. Resume or use a new --tensorboard-dir.'
            )
        self.needs_history = resume_step is not None and (not existing or reset_history)
        self.writer = SummaryWriter(
            log_dir=str(self.log_dir),
            flush_secs=15,
            purge_step=0 if reset_history else (resume_step + 1 if resume_step is not None else None),
        )
        atexit.register(self.close)
        print(f'TensorBoard: {self.log_dir}', flush=True)

        if task == 'classifier':
            description = (
                'Train: random crops, epoch averages. Val: full images and four quadrants without resizing, '
                'pseudo cluster labels. Best: full accuracy, then all four quadrants correct, then lower '
                '50:50 full/quadrant CE. Accuracy is a fraction (0..1).'
            )
            layout = {
                'Classifier': {
                    'Cross entropy': ['Multiline', ['train/loss', 'val/loss']],
                    'Accuracy': ['Multiline', ['train/accuracy', 'val/accuracy']],
                }
            }
        else:
            description = (
                'Train loss: average over the logging interval. Train PSNR/SSIM: '
                'the current random-crop minibatch at each logging update, measured before the optimizer update, '
                'excluding padded pixels. Val: mean of full-image metrics. L1 uses raw output; '
                'PSNR/SSIM use clamped [0,1] output. Grids are thumbnails; metrics use original pixels.'
            )
            layout = {
                'Restoration': {
                    'L1 error': ['Multiline', ['train/l1', 'val/loss']],
                    'PSNR': ['Multiline', ['train/psnr', 'val/psnr']],
                    'SSIM': ['Multiline', ['train/ssim', 'val/ssim']],
                }
            }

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
        f1 = np.divide(
            2 * true_positive, denominator, out=np.zeros_like(true_positive), where=denominator != 0
        )
        self.scalars(
            'val',
            {
                'loss': metrics['cross_entropy'],
                'accuracy': metrics['accuracy'],
                'macro_f1': f1.mean(),
            },
            step,
        )
        self.scalars(
            'val/class_accuracy',
            {f'kernel_{i}': value for i, value in enumerate(metrics['per_class_accuracy'])},
            step,
        )
        self.scalars(
            'val/quadrants',
            {
                key: metrics.get(key)
                for key in (
                    'quadrant_accuracy',
                    'quadrant_cross_entropy',
                    'quadrant_all_correct_rate',
                    'quadrant_unanimous_rate',
                    'quadrant_mean_probability_accuracy',
                    'quadrant_mean_probability_cross_entropy',
                    'selection_cross_entropy',
                )
            },
            step,
        )

        if 'quadrant_correct_count_histogram' in metrics:
            self.scalars(
                'val/quadrant_correct_counts',
                {
                    f'{number}_of_4': count
                    for number, count in zip(
                        metrics['quadrant_correct_count_order'], metrics['quadrant_correct_count_histogram']
                    )
                },
                step,
            )

        import matplotlib.pyplot as plt

        matrices = [('confusion_matrix', confusion, 'Full images')]
        if 'quadrant_confusion_matrix' in metrics:
            matrices.append(
                ('quadrant_confusion_matrix', metrics['quadrant_confusion_matrix'], 'Four quadrants')
            )
        for tag, matrix, title in matrices:
            figure, axis = plt.subplots(figsize=(5, 4))
            axis.imshow(matrix, cmap='Blues', vmin=0)
            for target, row in enumerate(matrix):
                for predicted, count in enumerate(row):
                    axis.text(predicted, target, str(int(count)), ha='center', va='center')
            axis.set(
                xticks=range(len(matrix)),
                yticks=range(len(matrix)),
                xlabel='Predicted kernel ID',
                ylabel='Pseudo target kernel ID',
                title=f'{title}: validation at update {step}',
            )
            figure.tight_layout()
            self.writer.add_figure(f'val/{tag}', figure, global_step=step, close=True)

        if 'quadrant_correct_count_histogram' in metrics:
            from utils.utils_visualization import quadrant_correct_counts_figure

            figure = quadrant_correct_counts_figure(metrics)
            self.writer.add_figure('val/quadrant_correct_counts', figure, global_step=step, close=True)

    def replay_history(self, history):
        """Import existing scalar history when adding TensorBoard on resume."""
        if not self.needs_history:
            return
        if self.task == 'classifier':
            for row in history.get('epochs', []):
                self.scalars('train', {key: row[key] for key in ('loss', 'accuracy')}, row['update'])
                self.scalars(
                    'learning_rate', {key: row.get(key) for key in ('backbone_lr', 'head_lr')}, row['update']
                )
            for row in history.get('validation', []):
                self.classifier_validation(row, row['update'])
            for row in history.get('validation_c4', []):
                self.scalars(
                    'val_c4',
                    {
                        key: row.get(key)
                        for key in (
                            'accuracy',
                            'cross_entropy',
                            'quadrant_all_correct_rate',
                            'selection_cross_entropy',
                        )
                    },
                    row['update'],
                )
        else:
            for split in ('train', 'validation'):
                for row in history.get(split, []):
                    self.scalars(
                        'val' if split == 'validation' else 'train',
                        {
                            **{key: row.get(key) for key in ('loss', 'psnr', 'ssim')},
                            **({'l1': row.get('l1_loss', row.get('loss'))} if split == 'train' else {}),
                        },
                        row['update'],
                    )

            for row in history.get('validation_c4', []):
                self.scalars('val_c4', {key: row.get(key) for key in ('loss', 'psnr', 'ssim')}, row['update'])

        if self.task == 'deblur':
            for split, tag in [('validation_raw', 'val_raw'), ('validation_c4_raw', 'val_c4_raw')]:
                for row in history.get(split, []):
                    self.scalars(tag, {key: row.get(key) for key in ('loss', 'psnr', 'ssim')}, row['update'])

        self.flush()

    def flush(self):
        if self.writer is not None:
            self.writer.flush()

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
        atexit.unregister(self.close)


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
    groups = [
        [i for i, r in enumerate(records) if r.get('kernel_id', r['cluster_id']) == c] for c in range(5)
    ]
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
            draw.text(
                (x, y + 196), f"{records[index]['image_id']} | Kernel {column}", fill='white', font=_font(14)
            )
            if scores is not None:
                score = scores[index]
                draw.text(
                    (x, y + 214),
                    f"PSNR {float(score['psnr']):.2f} | SSIM {score['ssim']:.4f}",
                    fill='#c7cdd6',
                    font=_font(13),
                )
    return canvas


class ValidationGrids:
    def __init__(self, output_dir, records, logger):
        self.folder = Path(output_dir) / 'validation_grids'
        self.records = records
        self.logger = logger
        self.references_logged = False
        self.run_name = Path(output_dir).name

    def save(self, images, scores, summary, step, *, raw=False):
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
                    grid = validation_grid(
                        self.records,
                        previews,
                        f'{self.run_name} | {name.upper()} | fixed pseudo-kernel columns',
                    )
                    grid.save(path)

                self.logger.image(f'validation/{name}', grid, step)

            self.references_logged = True

        title = f"{self.run_name} | {summary.get('model_weights', 'raw').upper()} | Iteration {step:06d} | PSNR {float(summary['psnr']):.2f} | SSIM {summary['ssim']:.4f}"
        grid = validation_grid(self.records, images, title, scores)
        folder = self.folder.with_name('validation_grids_raw') if raw else self.folder
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'{step:06d}.png'
        temporary = path.with_suffix('.tmp')
        grid.save(temporary, format='PNG')
        temporary.replace(path)
        if not raw:
            self.logger.image('validation/restored', grid, step)
