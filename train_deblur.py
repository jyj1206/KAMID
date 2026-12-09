import argparse
import json
import shutil
import time
from collections import Counter

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from builds.build_model import build_deblur_model
from datasets.build_dataset import RandomBatchSampler, build_deblur_records
from datasets.classifier_dataset import read_rgb, to_input
from datasets.paired_image_datasets import PairedImageDataset
from datasets.transforms import get_transforms
from kernel_estimation.kernel_ops import load_kernel_pool
from utils.utils_checkpoint import load_deblur_classifier, load_pretrained_backbone, save_checkpoint
from utils.utils_config import read_deblur_config, save_config
from utils.utils_io import resolve, save_json, save_rgb, write_csv
from utils.utils_metric import metrics_from_images, restoration_summary
from utils.utils_runtime import configure_runtime, seed_all
from utils.utils_tensorboard import TrainingLogger, ValidationGrids, training_restoration_metrics


def plot_history(history, path, final_training=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 1 if final_training else 2,
                               figsize=(5 if final_training else 10, 4), squeeze=False)
    axes = axes[0]
    axes[0].plot([r['update'] for r in history['train']], [r['loss'] for r in history['train']])
    axes[0].set(xlabel='Iteration', ylabel='L1 loss')
    if not final_training:
        axes[1].plot([r['update'] for r in history['validation']], [float(r['psnr']) for r in history['validation']])
        axes[1].set(xlabel='Iteration', ylabel='Validation PSNR (dB)')
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description='Train KAMIR or an unconditioned restoration backbone.')
    parser.add_argument('--config', default='config/deblur/kamir_original.yaml')
    parser.add_argument('--device')
    parser.add_argument('--output-dir')
    parser.add_argument('--resume', help='Resume last.pt in its original output directory')
    parser.add_argument('--tensorboard-dir', default='tensorboard', help='Shared TensorBoard root; task and experiment subdirectories are added automatically.')
    parser.add_argument('--no-tensorboard', action='store_true')
    args = parser.parse_args()

    config = read_deblur_config(args.config)
    if not config.get('training'):
        parser.error('This config is inference-only. Use evaluation_deblur.py or test_deblur.py.')
    training = config['training']
    final_training = training.get('mode', 'split') == 'final'
    runtime = config['runtime']
    device = configure_runtime(runtime, args.device)
    output = resolve(args.output_dir or config['experiment']['output_dir'])
    resume = None
    if args.resume:
        resume_path = resolve(args.resume)
        if resume_path.name != 'last.pt':
            raise ValueError('Resume from last.pt; milestone checkpoints are for evaluation.')
        resume = torch.load(resume_path, map_location='cpu', weights_only=True)
        if resume.get('format') != 'kamir_deblur_v1' or resume['config'] != config:
            raise ValueError('Resume requires the same deblur config, including the iteration budget.')
        if resume_path.parent.resolve() != output.resolve():
            raise ValueError('Resume in the original output directory.')
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')

    conditioned = config['model']['name'] == 'kamir'
    kernels = None
    kernel_metadata = None
    classifier_metadata = None
    if conditioned:
        kernels, kernel_metadata = load_kernel_pool(config['kernel']['path'], config['dataset']['assignments'])
        if kernels.shape[-1] != config['model']['args'].get('kernel_size', 31):
            raise ValueError('Kernel pool size differs from model.args.kernel_size.')
        classifier, classifier_metadata = load_deblur_classifier(
            config, 'cpu' if final_training else device, resume['classifier'] if resume else None,
        )

    train_records, val_records, provenance = build_deblur_records(config)
    if conditioned:
        with torch.inference_mode():
            for row in tqdm(
                val_records, desc='Validation kernel selection', unit='image',
                dynamic_ncols=True,
            ):
                image = to_input(read_rgb(row['lq_path'])).unsqueeze(0).to(device)
                logits = classifier(image)[0].float()
                if not torch.isfinite(logits).all():
                    raise ValueError('Classifier returned non-finite logits.')
                row['selected_cluster_id'] = int(logits.argmax())
        del classifier

    if resume and any((
        resume['provenance'] != provenance,
        resume['train_records'] != train_records,
        resume['val_records'] != val_records,
        resume['kernel_metadata'] != kernel_metadata,
    )):
        raise ValueError('Training data, validation data or kernel artifacts changed.')

    seed_all(runtime['seed'])
    model = build_deblur_model(config)
    initialization = resume['initialization'] if resume else None
    if resume:
        model.load_state_dict(resume['model'])
    elif config['model']['initialization'] == 'pretrained':
        initialization = load_pretrained_backbone(model, config['model']['pretrained_weights'])
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training['lr'], betas=tuple(training['betas']),
        weight_decay=training['weight_decay'],
    )

    update = resume['update'] if resume else 0
    best = resume['best'] if resume else None
    history = resume['history'] if resume else {'train': [], 'validation': []}
    if resume:
        optimizer.load_state_dict(resume['optimizer'])
        torch.set_rng_state(resume['rng'])
        if device.type == 'cuda' and resume['cuda_rng'] is not None:
            torch.cuda.set_rng_state(resume['cuda_rng'], device)
    logger = TrainingLogger(
        'deblur', output, args.tensorboard_dir,
        resume_step=update if resume else None, enabled=not args.no_tensorboard,
    )
    logger.replay_history(history)
    grids = None if final_training else ValidationGrids(output, val_records, logger)
    if update >= training['iterations']:
        print(f'Already completed {update} iterations: {output}')
        logger.close()
        return

    transform = get_transforms('train')
    train_dataset = PairedImageDataset(records=train_records, patch_size=config['dataset']['crop_size'], transform=transform)
    val_dataset = None if final_training else PairedImageDataset(records=val_records, transform=transform)
    sampler = RandomBatchSampler(len(train_records), training['batch_size'], training['iterations'], runtime['seed'], start=update)
    loader = DataLoader(
        train_dataset, batch_sampler=sampler, num_workers=runtime['num_workers'],
        pin_memory=device.type == 'cuda', persistent_workers=runtime['num_workers'] > 0,
        generator=torch.Generator().manual_seed(runtime['seed']),
        multiprocessing_context='spawn' if runtime['num_workers'] else None,
    )
    use_amp = False
    if runtime['amp'] and device.type == 'cuda':
        with torch.cuda.device(device):
            use_amp = torch.cuda.is_bf16_supported()
    device_kernels = kernels.to(device) if kernels is not None else None

    output.mkdir(parents=True, exist_ok=True)
    save_config(config, output / 'config.yaml')
    save_json(output / 'dataset_summary.json', {
        'train_count': len(train_records), 'val_count': len(val_records),
        'source_counts': dict(Counter(row['source'] for row in train_records)),
        'batch_size': training['batch_size'], 'sampling': 'shuffle the entire pool each pass',
        'sources': config['dataset']['sources'], 'provenance': provenance,
        'kernel': kernel_metadata, 'classifier': classifier_metadata,
        'precision': 'bfloat16 autocast' if use_amp else 'float32',
        'training_mode': 'final' if final_training else 'split',
        'validation': 'disabled; all assignment images used for training' if final_training else 'full RGB, no border exclusion, clamped float output before PNG quantization',
    })
    checkpoint = {
        'format': 'kamir_deblur_v1', 'config': config, 'initialization': initialization,
        'train_records': train_records, 'val_records': val_records, 'provenance': provenance,
        'kernels': kernels, 'kernel_metadata': kernel_metadata, 'classifier': classifier_metadata,
    }
    start_time = time.monotonic()
    loss_sum = resume.get('loss_sum', 0.0) if resume else 0.0
    loss_count = resume.get('loss_count', 0) if resume else 0
    model.train()

    progress = tqdm(
        loader, total=training['iterations'], initial=update,
        desc='Train', unit='step', dynamic_ncols=True,
    )
    for batch in progress:
        lq, hq, mask = (batch[key].to(device) for key in ('lq', 'hq', 'mask'))
        selected = device_kernels[batch['cluster_id'].to(device)] if conditioned else None
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            restored = model(lq, selected)
            errors = (restored.float() - hq).abs() * mask
            loss = (errors.sum((1, 2, 3)) / (mask.sum((1, 2, 3)) * 3)).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss.')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), training['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        update += 1
        loss_sum += loss.item()
        loss_count += 1
        progress.set_postfix(
            loss=f'{loss_sum / loss_count:.5f}',
            lr=f'{optimizer.param_groups[0]["lr"]:.2e}', refresh=False,
        )

        final = update == training['iterations']
        if update % training['log_every'] == 0 or final:
            crop_metrics = training_restoration_metrics(restored, hq, mask)
            log = {'update': update, 'loss': loss_sum / loss_count, 'lr': optimizer.param_groups[0]['lr'], **crop_metrics}
            history['train'].append(log)
            logger.scalars('train', {'loss': log['loss'], **crop_metrics}, update)
            logger.scalars('learning_rate', {'lr': log['lr']}, update)
            logger.flush()
            tqdm.write(json.dumps(log))
            loss_sum = 0.0
            loss_count = 0

        validation_due = not final_training and (
            update % training['validate_every'] == 0 or final or update in training['milestones']
        )
        improved = False
        if validation_due:
            model.eval()
            scores = []
            images = []
            with torch.inference_mode():
                for index, row in enumerate(tqdm(
                    val_records, desc='Validation', unit='image',
                    dynamic_ncols=True, leave=False,
                )):
                    sample = val_dataset[index]
                    inputs = sample['lq'].unsqueeze(0).to(device)
                    target = sample['hq'].unsqueeze(0).to(device)
                    cluster = row.get('selected_cluster_id')
                    kernel = device_kernels[cluster:cluster + 1] if conditioned else None
                    restored = model(inputs, kernel).float()
                    if not torch.isfinite(restored).all():
                        raise RuntimeError('Non-finite validation image.')
                    validation_loss = (restored - target).abs().mean().item()
                    restored = restored.clamp(0, 1)
                    metrics = metrics_from_images(restored, target)
                    baseline = metrics_from_images(inputs, target)
                    scores.append({
                        'image_id': row['image_id'], 'filename': sample['filename'], 'cluster_id': cluster,
                        **metrics, 'loss': validation_loss,
                        'input_psnr': baseline['psnr'], 'input_ssim': baseline['ssim'],
                    })
                    images.append((sample['filename'], restored.cpu()))
            summary = restoration_summary(scores)
            summary['loss'] = sum(row['loss'] for row in scores) / len(scores)
            summary['update'] = update
            history['validation'].append(summary)
            improved = best is None or (float(summary['psnr']), summary['ssim']) > (float(best['psnr']), best['ssim'])
            if improved:
                best = summary.copy()
                for filename, image in images:
                    save_rgb(output / 'validation' / 'images' / filename, image)
                write_csv(output / 'validation' / 'scores.csv', scores)
                save_json(output / 'validation' / 'summary.json', summary)
            tqdm.write(f'Validation: {json.dumps(summary)}')
            logger.scalars('val', {key: summary[key] for key in ('loss', 'psnr', 'ssim')}, update)
            logger.scalars('input', {'psnr': summary['input_psnr'], 'ssim': summary['input_ssim']}, update)
            logger.scalars('best', {'psnr': best['psnr'], 'ssim': best['ssim']}, update)
            grids.save([image for _, image in images], scores, summary, update)
            logger.flush()
            model.train()

        save_due = update % training['save_every'] == 0 or validation_due or final or update in training['milestones']
        if save_due:
            checkpoint.update({
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'update': update,
                'best': best, 'history': history, 'rng': torch.get_rng_state(),
                'loss_sum': loss_sum, 'loss_count': loss_count,
                'cuda_rng': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
            })
            if improved:
                save_checkpoint(output / 'best.pt', checkpoint)
            save_checkpoint(output / 'last.pt', checkpoint)
            if final_training and final:
                save_checkpoint(output / 'final.pt', checkpoint)
            if update in training['milestones']:
                save_checkpoint(output / f'iteration_{update}.pt', checkpoint)
                if (output / 'best.pt').exists():
                    shutil.copyfile(output / 'best.pt', output / f'best_at_{update}.pt')
            save_json(output / 'history.json', history)

    plot_history(history, output / 'learning_curves.png', final_training=final_training)
    save_json(output / 'summary.json', {'best': best, 'completed_updates': update, 'session_seconds': time.monotonic() - start_time})
    if final_training:
        print(f'Completed {update} iterations without validation. Final checkpoint: {output / "final.pt"}', flush=True)
    else:
        print(f'Completed. Best checkpoint: {output / "best.pt"}', flush=True)
    logger.close()


if __name__ == '__main__':
    main()
