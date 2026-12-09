from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from .utils_io import sha256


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
