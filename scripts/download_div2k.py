import argparse
import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image

BASE_URL = 'https://data.vision.ee.ethz.ch/cvl/DIV2K/'
SPLITS = {'train': (1, 800), 'valid': (801, 900)}
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / 'data' / 'DIV2K'


def download(url, target):
    if target.exists():
        return
    part = target.with_suffix(target.suffix + '.part')
    for attempt in range(4):
        try:
            offset = part.stat().st_size if part.exists() else 0
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                if offset and response.status_code == 206:
                    if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise RuntimeError('Unexpected Content-Range')
                else:
                    offset = 0

                expected = response.headers.get('Content-Length')
                expected = offset + int(expected) if expected is not None else None
                total = offset
                last_progress = time.monotonic()

                with part.open('ab' if offset else 'wb') as stream:
                    for chunk in response.iter_content(4 * 1024 * 1024):
                        if not chunk:
                            continue
                        stream.write(chunk)
                        total += len(chunk)
                        if time.monotonic() - last_progress > 15:
                            print(f'{target.name}: {total / 1e6:.0f} MB downloaded', flush=True)
                            last_progress = time.monotonic()

                if expected is not None and total != expected:
                    raise IOError(f'Incomplete response: {total} != {expected}')

            part.replace(target)
            return
        except (requests.RequestException, IOError) as error:
            if attempt == 3:
                raise
            print(f'Retry {attempt + 1}: {target.name}: {error}', flush=True)
            time.sleep(2)


def process_split(split, root):
    first, last = SPLITS[split]
    folder = f'DIV2K_{split}_HR'
    archive = root / 'archives' / (folder + '.zip')
    url = BASE_URL + archive.name
    print(f'START {split}: {url}', flush=True)
    download(url, archive)
    with archive.open('rb') as stream:
        archive_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    expected = {f'{folder}/{i:04d}.png' for i in range(first, last + 1)}
    rows = []
    with zipfile.ZipFile(archive) as archive_file:
        members = {entry.filename: entry for entry in archive_file.infolist() if not entry.is_dir()}
        if set(members) != expected:
            raise RuntimeError(f'Unexpected archive members in {archive}')
        destination = root / folder
        destination.mkdir(exist_ok=True)
        for index, name in enumerate(sorted(expected), 1):
            entry = members[name]
            target = destination / Path(name).name
            content = archive_file.read(entry)

            if target.exists():
                if target.read_bytes() != content:
                    raise FileExistsError(f'Existing image differs from official archive: {target}')
            else:
                part = target.with_suffix('.png.part')
                part.write_bytes(content)
                part.replace(target)

            with Image.open(target) as image:
                size = list(image.size)
                mode = image.mode
                image.verify()

            rows.append(
                {
                    'file': str(target.relative_to(root)),
                    'bytes': len(content),
                    'sha256': hashlib.sha256(content).hexdigest(),
                    'size': size,
                    'mode': mode,
                }
            )
            if index % 100 == 0 or index == len(expected):
                print(f'{split}: {index}/{len(expected)} images extracted and verified', flush=True)
    return {
        'split': split,
        'source_url': url,
        'archive': str(archive.relative_to(root)),
        'archive_bytes': archive.stat().st_size,
        'archive_sha256': archive_hash,
        'verified_image_count': len(rows),
        'files': rows,
    }


def main():
    parser = argparse.ArgumentParser(
        description='Download and verify DIV2K training and validation HR images.'
    )
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--splits', nargs='+', choices=list(SPLITS), default=list(SPLITS))
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    root = args.root.resolve()
    (root / 'archives').mkdir(parents=True, exist_ok=True)
    if args.workers < 1:
        parser.error('--workers must be positive')
    splits = list(dict.fromkeys(args.splits))
    with ThreadPoolExecutor(max_workers=min(args.workers, len(splits))) as pool:
        results = list(pool.map(lambda split: process_split(split, root), splits))
    manifest = {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'official_homepage': BASE_URL,
        'test_hr': {
            'status': 'not_publicly_released',
            'range': '0901-1000',
            'note': 'Official page provides HR download links only for train and validation.',
        },
        'splits': results,
    }
    path = root / 'download_manifest.json'
    temporary = path.with_suffix('.json.part')
    temporary.write_text(json.dumps(manifest, indent=2) + '\n')
    temporary.replace(path)
    print(f'DONE: {sum(r["verified_image_count"] for r in results)} HR images; {path}', flush=True)


if __name__ == '__main__':
    main()
