import hashlib
import os
import shutil
from errno import EXDEV
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from .utils_io import ROOT, resolve, run_output_dir, sha256

SUBMISSION_NAME_MAX_LENGTH = 64


def create_submission_zip(input_dir, restored_dir, destination):
    input_dir, restored_dir, destination = map(Path, (input_dir, restored_dir, destination))
    inputs = {path.name: path for path in input_dir.glob('*.png')}
    restored = {path.name: path for path in restored_dir.glob('*.png')}
    if not inputs or inputs.keys() != restored.keys():
        raise ValueError('Restored filenames must exactly match the test inputs.')

    records = []
    for name in sorted(inputs):
        with Image.open(inputs[name]) as source, Image.open(restored[name]) as output:
            if output.format != 'PNG' or output.mode != 'RGB' or output.size != source.size:
                raise ValueError(f'Invalid restored RGB PNG: {name}')
            output.load()
            records.append({'filename': name, 'size': list(output.size), 'sha256': sha256(restored[name])})

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    with ZipFile(temporary, 'w', compression=ZIP_DEFLATED) as archive:
        for name in sorted(restored):
            archive.write(restored[name], arcname=name)
    temporary.replace(destination)
    return {'images': records, 'zip_sha256': sha256(destination), 'layout': 'RGB PNG files at ZIP root'}


def _submission_filename(stem, variant_suffix, index):
    number = '' if index == 1 else f'_{index}'
    suffix = f'{variant_suffix}{number}.zip'
    if len(stem) + len(suffix) <= SUBMISSION_NAME_MAX_LENGTH:
        return stem + suffix

    digest = hashlib.sha256((stem + variant_suffix).encode('utf-8')).hexdigest()[:8]
    if len(suffix) + len(digest) + 1 >= SUBMISSION_NAME_MAX_LENGTH:
        suffix = f'{number}.zip'
    prefix_length = SUBMISSION_NAME_MAX_LENGTH - len(digest) - len(suffix) - 1
    return f'{stem[:prefix_length].rstrip("_-")}_{digest}{suffix}'


def publish_submission_zip(archive, experiment_dir, filename, *, variant_suffix='', fixed_name=False):
    experiment = Path(os.path.abspath(resolve(experiment_dir)))
    deblur_results = ROOT / 'results' / 'deblur'
    if experiment.is_relative_to(deblur_results):
        subdirectory = experiment.relative_to(ROOT / 'results')
    else:
        subdirectory = run_output_dir(experiment, 'test').parent.relative_to(ROOT / 'runs')

    directory = ROOT / 'submission' / subdirectory
    directory.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    archive = Path(archive)
    copy = None

    try:
        index = 1
        while True:
            candidate = directory / _submission_filename(stem, variant_suffix, index)
            if candidate.with_suffix('').exists():
                if fixed_name:
                    raise FileExistsError(candidate.with_suffix(''))
                index += 1
                continue
            try:
                os.link(copy or archive, candidate)
                return candidate
            except FileExistsError:
                if fixed_name:
                    raise
                index += 1
            except OSError as error:
                if error.errno != EXDEV or copy is not None:
                    raise
                with NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as temporary:
                    copy = Path(temporary.name)
                shutil.copyfile(archive, copy)
    finally:
        if copy is not None:
            copy.unlink(missing_ok=True)


def publish_submission_images(images, archive):
    archive = Path(archive)
    destination = archive.with_suffix('')
    if destination.exists():
        raise FileExistsError(f'Submission image directory already exists: {destination}')
    with TemporaryDirectory(prefix='.submission_images_', dir=archive.parent) as staging:
        staged_images = Path(staging) / 'images'
        shutil.copytree(images, staged_images)
        staged_images.rename(destination)
    return destination
