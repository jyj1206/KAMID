import hashlib
import json
import os
from pathlib import Path
import tempfile
import warnings
from zipfile import BadZipFile

import numpy as np
import torch


def _tensor_identity(tensor):
    array = tensor.detach().cpu().contiguous().numpy()
    return {
        'shape': list(array.shape),
        'dtype': str(array.dtype),
        'sha256': hashlib.sha256(memoryview(array).cast('B')).hexdigest(),
    }


class NormalEquationCache:
    def __init__(self, directory, device, tile_size, gram_backend):
        self.directory = Path(directory)
        device = torch.device(device)
        hardware = {'type': device.type}
        if device.type == 'cuda':
            hardware.update(name=torch.cuda.get_device_name(device),
                            capability=list(torch.cuda.get_device_capability(device)),
                            cuda_version=torch.version.cuda)
        else:
            hardware['threads'] = torch.get_num_threads()
        self.settings = {
            'format': 'normal_equations_v1',
            'objective': 'mean_per_image_sum_squared_rgb_error',
            'dtype': 'float64', 'boundary': 'zero', 'pixel_stride': 1,
            'tile_size': tile_size, 'gram_backend': gram_backend,
            'torch_version': str(torch.__version__), 'hardware': hardware,
            'implementation_sha256': hashlib.sha256(
                Path(__file__).with_name('spatial_estimation.py').read_bytes()).hexdigest(),
        }

    @staticmethod
    def _validate(gram, rhs, size):
        n = size * size
        if (gram.shape != (n, n) or rhs.shape != (n,)
                or gram.dtype != np.float64 or rhs.dtype != np.float64
                or not np.isfinite(gram).all() or not np.isfinite(rhs).all()):
            raise ValueError('Invalid FP64 normal-equation arrays.')

    def get_or_build(self, pairs, indices, cluster, size, border, build):
        # Hash the tensors actually fed to the estimator, including decoding
        # and transforms. Paths/mtimes alone cannot detect changed input pixels.
        if len(pairs) != len(indices) or not pairs:
            raise ValueError('Cache requires matching, nonempty pairs and indices.')
        inputs = [{'index': int(index), 'hq': _tensor_identity(hq), 'lq': _tensor_identity(lq)}
                  for index, (hq, lq) in zip(indices, pairs)]
        metadata = json.dumps({**self.settings, 'cluster': int(cluster),
                               'size': size, 'border': border, 'inputs': inputs},
                              sort_keys=True, separators=(',', ':'))
        key = hashlib.sha256(metadata.encode()).hexdigest()
        path = (self.directory / f'{size}x{size}' / f'border_{border}'
                / f'cluster_{cluster}_{key}.npz')
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as saved:
                    if saved['metadata'].item() != metadata:
                        raise ValueError('Cache metadata mismatch.')
                    gram, rhs = saved['gram'], saved['rhs']
                self._validate(gram, rhs, size)
                print(f'  [CACHE HIT] {path}', flush=True)
                return gram, rhs
            except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
                warnings.warn(f'Invalid normal-equation cache; rebuilding {path}: {error}',
                              RuntimeWarning)

        print(f'  [CACHE MISS] {path}', flush=True)
        gram, rhs = build()
        self._validate(gram, rhs, size)
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # One atomic file contains arrays and metadata. Unique temporary
            # names keep concurrent runs or an interrupted write from exposing
            # a partial cache entry. np.savez stores the FP64 arrays losslessly.
            with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent,
                                             prefix=f'.{path.stem}_', suffix='.tmp',
                                             delete=False) as stream:
                temporary = Path(stream.name)
                np.savez(stream, gram=gram, rhs=rhs, metadata=np.asarray(metadata))
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
            print(f'  [CACHE SAVED] {path}', flush=True)
        except OSError as error:
            warnings.warn(f'Could not save normal-equation cache {path}: {error}', RuntimeWarning)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return gram, rhs
