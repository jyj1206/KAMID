import argparse
import json

import torch

from builds.build_model import build_deblur_model
from datasets.classifier_dataset import read_rgb, to_input
from datasets.single_image_datasets import SingleImageDataset
from datasets.transforms import get_transforms
from kernel_estimation.kernel_ops import load_kernel_pool
from test_classifier import collect_test_groups
from utils.utils_checkpoint import load_deblur_checkpoint, load_deblur_classifier, load_pretrained_backbone
from utils.utils_config import read_deblur_config
from utils.utils_io import resolve, run_output_dir, save_json, save_rgb, sha256, write_csv
from utils.utils_runtime import configure_runtime
from utils.utils_submission import create_submission_zip


def main():
    parser = argparse.ArgumentParser(description='Restore test PNGs and create a submission ZIP.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--weights')
    source.add_argument('--config')
    parser.add_argument('--device')
    parser.add_argument('--input-dir')
    parser.add_argument('--output-dir')
    parser.add_argument('--selection-file', help='Validation-selected Wiener settings')
    args = parser.parse_args()

    checkpoint = None
    initialization = None
    if args.weights:
        model, checkpoint = load_deblur_checkpoint(args.weights, 'cpu')
        config = checkpoint['config']
    else:
        config = read_deblur_config(args.config)
        if config.get('training'):
            parser.error('Use --weights for trained models; --config is for inference-only baselines.')
        model = build_deblur_model(config)
        if config['model']['name'] != 'wiener':
            initialization = load_pretrained_backbone(model, config['model']['pretrained_weights'])

    name = config['model']['name']
    if args.selection_file and name != 'wiener':
        parser.error('--selection-file is only for Wiener filtering.')
    device = configure_runtime(config['runtime'], args.device)
    input_dir = resolve(args.input_dir or config['dataset']['test_dir'])
    default_output = run_output_dir(resolve(args.weights).parent, f'test_{resolve(args.weights).stem}') if checkpoint else run_output_dir(config['experiment']['output_dir'], 'test')
    output = resolve(args.output_dir) if args.output_dir else default_output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    dataset = SingleImageDataset(input_dir, split='', lq_dir='', transform=get_transforms('test'))
    conditioned = name in ('kamid', 'wiener')
    selections = {}
    predictions = []
    kernels = None
    kernel_metadata = None
    classifier_metadata = None
    wiener_selection = None

    if conditioned:
        if checkpoint:
            kernels = checkpoint['kernels']
            kernel_metadata = checkpoint['kernel_metadata']
        else:
            kernels, kernel_metadata = load_kernel_pool(config['kernel']['path'], config['dataset']['assignments'])
        classifier, classifier_metadata = load_deblur_classifier(config, device, checkpoint['classifier'] if checkpoint else None)
        if name == 'wiener':
            path = resolve(args.selection_file or config['wiener']['selection_file'])
            wiener_selection = json.loads(path.read_text())
            if (
                wiener_selection['kernel'] != kernel_metadata
                or wiener_selection['classifier'] != classifier_metadata
                or wiener_selection['assignments_sha256'] != sha256(resolve(config['dataset']['assignments']))
                or wiener_selection['padding'] != model.padding
                or wiener_selection['selection'] != 'classifier'
            ):
                raise ValueError('Wiener selection does not match the current kernels, classifier or settings.')
            eta = wiener_selection['eta']
            if not isinstance(eta, (int, float)) or not 0 < eta < float('inf'):
                raise ValueError('Invalid Wiener eta.')
            model.eta = eta
        groups = collect_test_groups(input_dir)
        with torch.inference_mode():
            for prefix, paths in sorted(groups.items()):
                probabilities = []
                for path in paths:
                    logits = classifier(to_input(read_rgb(path)).unsqueeze(0).to(device))[0].float()
                    if not torch.isfinite(logits).all():
                        raise ValueError('Classifier returned non-finite logits.')
                    probabilities.append(logits.softmax(0).cpu())
                mean = torch.stack(probabilities).mean(0)
                cluster = int(mean.argmax())
                for path in paths:
                    selections[path.name] = cluster
                predictions.append({'prefix': prefix, 'cluster_id': cluster, **{f'p_{i}': p for i, p in enumerate(mean.tolist())}})
        del classifier
        kernels = kernels.to(device)

    output.mkdir(parents=True, exist_ok=True)
    model = model.to(device).eval()
    with torch.inference_mode():
        for index in range(len(dataset)):
            image, filename = dataset[index]
            cluster = selections.get(filename)
            kernel = kernels[cluster:cluster + 1] if conditioned else None
            restored = model(image.unsqueeze(0).to(device), kernel)
            save_rgb(output / 'images' / filename, restored)
            print(f'[{index + 1}/{len(dataset)}] {filename}: kernel={cluster}', flush=True)

    if conditioned:
        write_csv(output / 'group_predictions.csv', predictions)
        save_json(output / 'selected_kernels.json', {
            'selections': selections, 'class_indexing': '0-based',
            'aggregation': 'mean softmax across prefix_1..4; no enforced class proportions',
        })
    manifest = create_submission_zip(input_dir, output / 'images', output / 'submission.zip')
    manifest.update(
        weights_sha256=sha256(resolve(args.weights)) if args.weights else None,
        initialization=initialization, kernel=kernel_metadata, classifier=classifier_metadata,
        wiener=wiener_selection, input_dir=str(input_dir),
        input_sha256={path.name: sha256(path) for path in dataset.image_paths},
    )
    save_json(output / 'manifest.json', manifest)
    print(f'Submission ZIP: {output / "submission.zip"}', flush=True)


if __name__ == '__main__':
    main()
