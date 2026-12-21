import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def half_bicubic_rgb(image):
    pixels = np.asarray(image, dtype=np.float64) / 255.0
    weights = np.array([-3, -9, 29, 111, 111, 29, -9, -3], dtype=np.float64) / 256
    for axis in (0, 1):
        length = pixels.shape[axis]
        output_length = (length + 1) // 2
        result = None

        for offset, weight in zip(range(-3, 5), weights):
            indices = 2 * np.arange(output_length) + offset
            indices %= 2 * length
            indices = np.where(indices < length, indices, 2 * length - 1 - indices)
            values = weight * np.take(pixels, indices, axis=axis)

            if result is None:
                result = values
            else:
                result += values

        pixels = result
    return np.floor(np.clip(pixels * 255.0, 0, 255) + 0.5).astype(np.uint8)


def process_file(source, output_dir, reference_dir, border):
    with Image.open(source) as image:
        if image.mode != 'RGB':
            raise ValueError(f'Expected RGB input, got {image.mode}: {source}')
        source_size = list(image.size)
        result = half_bicubic_rgb(image)

    if min(result.shape[:2]) <= 2 * border:
        raise ValueError(f'Image too small after scaling for border={border}: {source}')
    if border:
        result = np.ascontiguousarray(result[border:-border, border:-border])
    target = output_dir / source.name
    if target.exists():
        with Image.open(target) as image:
            if image.mode != 'RGB' or not np.array_equal(np.asarray(image), result):
                raise FileExistsError(f'Existing output differs; choose another output directory: {target}')
    else:
        part = target.with_suffix('.png.part')
        Image.fromarray(result).save(part, format='PNG')
        part.replace(target)

    with source.open('rb') as stream:
        source_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    with target.open('rb') as stream:
        output_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    row = {
        'file': source.name,
        'source_size': source_size,
        'output_size': [result.shape[1], result.shape[0]],
        'source_sha256': source_hash,
        'output_sha256': output_hash,
    }
    if reference_dir is not None:
        reference = reference_dir / source.name
        if not reference.is_file():
            raise FileNotFoundError(f'Missing reference: {reference}')
        with Image.open(reference) as image:
            if image.mode != 'RGB':
                raise ValueError(f'Expected RGB reference: {reference}')
            reference_pixels = np.asarray(image)

        if reference_pixels.shape != result.shape:
            raise ValueError(f'Shape mismatch for {source.name}: {result.shape} vs {reference_pixels.shape}')
        error = result.astype(np.float64) - reference_pixels.astype(np.float64)
        squared = float(np.sum(error * error))
        count = result.size
        with reference.open('rb') as stream:
            reference_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        row['comparison'] = {
            'reference_sha256': reference_hash,
            'equal_pixels_all_channels': int(np.all(error == 0, axis=2).sum()),
            'different_channel_values': int(np.count_nonzero(error)),
            'channel_values': count,
            'fraction_equal_channel_values': float(np.mean(error == 0)),
            'max_abs_error_8bit': int(np.max(np.abs(error))),
            'sum_squared_error_8bit': squared,
            'rmse_8bit': float(np.sqrt(squared / count)),
            'exact_pixel_match': bool(np.array_equal(result, reference_pixels)),
        }
    return row


def main():
    parser = argparse.ArgumentParser(
        description='Create HQ images by halving DIV2K HR images with bicubic filtering and cropping.'
    )
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument(
        '--reference-dir', type=Path, help='Compare matching PNGs without using them to generate output.'
    )
    parser.add_argument('--border', type=int, default=100, help='Pixels removed per side AFTER halving.')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--report', type=Path, help='Default: output-dir/conversion_report.json')
    args = parser.parse_args()
    if args.border < 0 or args.workers < 1:
        parser.error('border must be nonnegative and workers positive')
    source_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    reference_dir = args.reference_dir.resolve() if args.reference_dir else None
    if output_dir == source_dir or output_dir == reference_dir:
        parser.error('output-dir must differ from input-dir and reference-dir')
    sources = sorted(source_dir.glob('*.png'))
    if not sources:
        parser.error(f'No PNG files in {source_dir}')
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(
            lambda source: process_file(source, output_dir, reference_dir, args.border), sources
        )
        for i, row in enumerate(results, 1):
            rows.append(row)
            if i % 10 == 0 or i == len(sources):
                print(f'Converted {i}/{len(sources)}: {row["file"]}', flush=True)

    summary = {'count': len(rows)}
    if reference_dir:
        comparisons = [row['comparison'] for row in rows]
        channel_count = sum(c['channel_values'] for c in comparisons)
        different = sum(c['different_channel_values'] for c in comparisons)
        summary.update(
            {
                'compared_images': len(comparisons),
                'exact_pixel_match_images': sum(c['exact_pixel_match'] for c in comparisons),
                'different_channel_values': different,
                'channel_values': channel_count,
                'fraction_equal_channel_values': 1 - different / channel_count,
                'max_abs_error_8bit': max(c['max_abs_error_8bit'] for c in comparisons),
                'max_image_rmse_8bit': max(c['rmse_8bit'] for c in comparisons),
                'pooled_rmse_8bit': float(
                    np.sqrt(sum(c['sum_squared_error_8bit'] for c in comparisons) / channel_count)
                ),
                'all_images_exact': all(c['exact_pixel_match'] for c in comparisons),
            }
        )

    report = args.report or (output_dir / 'conversion_report.json')
    report.parent.mkdir(parents=True, exist_ok=True)
    result = {
        'input_dir': str(source_dir),
        'output_dir': str(output_dir),
        'reference_dir': str(reference_dir) if reference_dir else None,
        'transform': {
            'scale': 0.5,
            'filter': 'antialiased Keys cubic a=-0.5',
            'dtype': 'float64 normalized RGB',
            'axis_order': ['height', 'width'],
            'rounding': 'floor(clip(x*255,0,255)+0.5)',
            'crop_per_side_after_resize': args.border,
        },
        'summary': summary,
        'files': rows,
    }
    temporary = report.with_suffix(report.suffix + '.part')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(report)
    print(json.dumps(summary, indent=2), flush=True)
    print(f'Report: {report}', flush=True)


if __name__ == '__main__':
    main()
