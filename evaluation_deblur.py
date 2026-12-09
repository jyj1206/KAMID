import argparse
import json

import torch

from builds.build_model import build_deblur_model
from datasets.classifier_dataset import build_records, read_rgb, to_input
from datasets.paired_image_datasets import PairedImageDataset
from datasets.transforms import get_transforms
from kernel_estimation.kernel_ops import load_kernel_pool
from utils.utils_checkpoint import load_deblur_checkpoint, load_deblur_classifier, load_pretrained_backbone
from utils.utils_config import read_deblur_config
from utils.utils_io import resolve, run_output_dir, save_json, save_rgb, sha256, write_csv
from utils.utils_metric import metrics_from_images, restoration_summary
from utils.utils_runtime import configure_runtime


def main():
    parser = argparse.ArgumentParser(description='Score full-resolution validation restorations.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--weights')
    source.add_argument('--config')
    parser.add_argument('--device')
    parser.add_argument('--output-dir')
    parser.add_argument('--selection', choices=('classifier', 'oracle', 'random'), default='classifier')
    parser.add_argument('--search-eta', action='store_true')
    args = parser.parse_args()

    checkpoint = None
    if args.weights:
        model, checkpoint = load_deblur_checkpoint(args.weights, 'cpu')
        config = checkpoint['config']
        if config.get('training', {}).get('mode') == 'final':
            parser.error('Final training used all assignment images and has no held-out validation. Use test_deblur.py.')
    else:
        config = read_deblur_config(args.config)
        if config.get('training'):
            parser.error('Use --weights to evaluate a trained model; --config is for inference-only baselines.')
        model = build_deblur_model(config)
        if config['model']['name'] != 'wiener':
            load_pretrained_backbone(model, config['model']['pretrained_weights'])

    device = configure_runtime(config['runtime'], args.device)
    name = config['model']['name']
    conditioned = name in ('kamid', 'wiener')
    if args.search_eta and (name != 'wiener' or args.selection != 'classifier'):
        parser.error('--search-eta requires Wiener and classifier selection.')
    if not conditioned and args.selection != 'classifier':
        parser.error('Kernel selection only applies to conditioned models.')
    folder_name = 'validation' if args.selection == 'classifier' else f'validation_{args.selection}'
    default_output = run_output_dir(resolve(args.weights).parent, f'{folder_name}_{resolve(args.weights).stem}') if checkpoint else run_output_dir(config['experiment']['output_dir'], folder_name)
    output = resolve(args.output_dir) if args.output_dir else default_output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')

    if checkpoint:
        records = checkpoint['val_records']
        kernels = checkpoint['kernels']
        kernel_metadata = checkpoint['kernel_metadata']
        classifier_metadata = checkpoint['classifier']
        for row in records:
            for kind in ('hq', 'lq'):
                if sha256(row[f'{kind}_path']) != row[f'{kind}_sha256']:
                    raise ValueError('Validation data changed since training.')
    else:
        _, records, _ = build_records(config, 'original')
        kernels = None
        kernel_metadata = None
        classifier_metadata = None
        if conditioned:
            kernels, kernel_metadata = load_kernel_pool(config['kernel']['path'], config['dataset']['assignments'])
            if args.selection == 'classifier':
                classifier, classifier_metadata = load_deblur_classifier(config, device)
                with torch.inference_mode():
                    for row in records:
                        logits = classifier(to_input(read_rgb(row['lq_path'])).unsqueeze(0).to(device))[0].float()
                        if not torch.isfinite(logits).all():
                            raise ValueError('Classifier returned non-finite logits.')
                        row['selected_cluster_id'] = int(logits.argmax())
                del classifier

    dataset = PairedImageDataset(records=records, transform=get_transforms('validation'))
    model = model.to(device).eval()
    kernels = kernels.to(device) if kernels is not None else None
    candidates = config['wiener']['eta_candidates'] if args.search_eta else [config['model']['args'].get('eta')]
    if name == 'wiener' and any(not isinstance(eta, (int, float)) or not 0 < eta < float('inf') for eta in candidates):
        raise ValueError('Wiener eta candidates must be finite and positive.')
    output.mkdir(parents=True, exist_ok=True)
    trials = []
    best = None

    with torch.inference_mode():
        for eta in candidates:
            if name == 'wiener':
                model.eta = eta
            rows = []
            images = []
            for index, record in enumerate(records):
                sample = dataset[index]
                lq = sample['lq'].unsqueeze(0).to(device)
                target = sample['hq'].unsqueeze(0).to(device)
                baseline = metrics_from_images(lq, target)
                if not conditioned:
                    clusters = [None]
                elif args.selection == 'random':
                    clusters = list(range(5))
                elif args.selection == 'oracle':
                    clusters = [record['cluster_id']]
                else:
                    clusters = [record['selected_cluster_id']]

                for cluster in clusters:
                    kernel = kernels[cluster:cluster + 1] if conditioned else None
                    restored = model(lq, kernel).float()
                    if not torch.isfinite(restored).all():
                        raise RuntimeError('Non-finite restored image.')
                    restored = restored.clamp(0, 1)
                    metrics = metrics_from_images(restored, target)
                    rows.append({
                        'image_id': record['image_id'], 'filename': sample['filename'], 'cluster_id': cluster,
                        **metrics, 'input_psnr': baseline['psnr'], 'input_ssim': baseline['ssim'],
                    })
                    relative = f'kernel_{cluster}/{sample["filename"]}' if args.selection == 'random' else sample['filename']
                    images.append((relative, restored.cpu()))
            summary = restoration_summary(rows)
            summary.update(eta=eta, images=len(records), selection=args.selection)
            trials.append(summary)
            improved = best is None or (float(summary['psnr']), summary['ssim']) > (float(best['psnr']), best['ssim'])
            if improved:
                best = summary
                write_csv(output / 'scores.csv', rows)
                for filename, image in images:
                    save_rgb(output / 'images' / filename, image)
            print(json.dumps(summary), flush=True)

    save_json(output / 'summary.json', {
        **best, 'trials': trials,
        'metrics': 'mean per-image RGB PSNR/SSIM, full frame, clamp [0,1] before PNG quantization',
        'random': 'exact expected score under uniform selection over five kernels; no image averaging' if args.selection == 'random' else None,
        'oracle': 'assignment pseudo-label, not a known physical ground-truth kernel' if args.selection == 'oracle' else None,
        'weights_sha256': sha256(resolve(args.weights)) if args.weights else None,
        'kernel': kernel_metadata, 'classifier': classifier_metadata,
    })
    if name == 'wiener':
        save_json(output / 'selection.json', {
            'eta': best['eta'], 'padding': model.padding, 'selection': args.selection,
            'assignments_sha256': sha256(resolve(config['dataset']['assignments'])),
            'kernel': kernel_metadata, 'classifier': classifier_metadata,
            'tuned_on_validation': bool(args.search_eta),
        })
    print(f'Saved validation results: {output}', flush=True)


if __name__ == '__main__':
    main()
