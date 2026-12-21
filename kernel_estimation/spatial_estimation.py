import ctypes
import ctypes.util
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import nnls

from kernel_estimation.kernel_ops import postprocess_kernel
from kernel_estimation.system_cache import NormalEquationCache


class _CudaSyrk:
    """Accumulate one triangle of a FP64 Gram matrix using native cuBLAS.

    A private handle preserves PyTorch's BLAS settings. Operations use the
    current PyTorch stream, so tensor lifetimes and dependencies remain valid.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        self.handle = ctypes.c_void_p()
        with torch.cuda.device(self.device):
            torch.cuda.current_blas_handle()  # Ensure cuBLAS has been loaded.
            library = ctypes.util.find_library('cublas')
            if library is None and Path('/proc/self/maps').exists():
                library = next(
                    (
                        line.split()[-1]
                        for line in Path('/proc/self/maps').read_text().splitlines()
                        if 'libcublas.so' in line
                    ),
                    None,
                )
            if library is None:
                raise RuntimeError('Cannot locate the loaded cuBLAS library.')
            self.lib = ctypes.CDLL(library)
            pointer = ctypes.c_void_p
            double_pointer = ctypes.POINTER(ctypes.c_double)
            signatures = {
                'cublasCreate_v2': [ctypes.POINTER(pointer)],
                'cublasDestroy_v2': [pointer],
                'cublasSetStream_v2': [pointer, pointer],
                'cublasDsyrk_v2': [
                    pointer,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    double_pointer,
                    pointer,
                    ctypes.c_int,
                    double_pointer,
                    pointer,
                    ctypes.c_int,
                ],
            }
            for name, arguments in signatures.items():
                function = getattr(self.lib, name)
                function.argtypes = arguments
                function.restype = ctypes.c_int
            self._check(self.lib.cublasCreate_v2(ctypes.byref(self.handle)))
            try:
                self._check(
                    self.lib.cublasSetStream_v2(
                        self.handle, pointer(torch.cuda.current_stream(self.device).cuda_stream)
                    )
                )
            except Exception:
                self.close()
                raise
        self.one = ctypes.c_double(1.0)

    @staticmethod
    def _check(status):
        if status:
            raise RuntimeError(f'cuBLAS FP64 SYRK failed with status {status}.')

    def add(self, gram, matrix):
        n, k = matrix.shape
        if matrix.dtype != torch.float64 or not matrix.is_contiguous():
            raise ValueError('SYRK requires a contiguous FP64 patch matrix.')
        with torch.cuda.device(self.device):
            # Row-major matrix is column-major matrix.T. Column-major upper
            # triangle (uplo=1) is the row-major lower triangle; trans=1 is T.
            self._check(
                self.lib.cublasDsyrk_v2(
                    self.handle,
                    1,
                    1,
                    n,
                    k,
                    ctypes.byref(self.one),
                    ctypes.c_void_p(matrix.data_ptr()),
                    k,
                    ctypes.byref(self.one),
                    ctypes.c_void_p(gram.data_ptr()),
                    n,
                )
            )

    def close(self):
        if self.handle.value:
            with torch.cuda.device(self.device):
                self.lib.cublasDestroy_v2(self.handle)
            self.handle = ctypes.c_void_p()


def build_kernel_system(
    pairs, size, border, device="cpu", tile_size=32, gram_backend="gemm", *, boundary='zero', edge_only=False
):
    """Accumulate the normal equations over RGB tiles in float64."""
    if type(tile_size) is not int or tile_size < 1:
        raise ValueError('tile_size must be a positive integer.')
    if gram_backend not in ('auto', 'gemm', 'syrk'):
        raise ValueError('gram_backend must be auto, gemm or syrk.')
    device = torch.device(device)
    accumulator = None
    use_syrk = gram_backend in ('syrk', 'auto')
    if use_syrk and device.type == 'cuda':
        try:
            accumulator = _CudaSyrk(device)
        except (OSError, AttributeError, RuntimeError) as error:
            if gram_backend == 'syrk':
                raise
            warnings.warn(f'FP64 SYRK unavailable; using GEMM: {error}', RuntimeWarning)
    elif gram_backend == 'syrk':
        raise ValueError('Explicit syrk backend requires CUDA; use auto or gemm on CPU.')
    try:
        print(
            f'  Matrix backend: {"FP64 SYRK" if accumulator else "FP64 GEMM"}, tile={tile_size}', flush=True
        )
        return _build_kernel_system(pairs, size, border, device, tile_size, accumulator, boundary, edge_only)
    finally:
        if accumulator is not None:
            accumulator.close()


def _build_kernel_system(pairs, size, border, device, tile_size, accumulator, boundary, edge_only):
    if size <= 0 or size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number.")
    if border < 0:
        raise ValueError("Border must be nonnegative.")

    device = torch.device(device)
    radius = size // 2
    gram = torch.zeros((size * size, size * size), dtype=torch.float64, device=device)
    rhs = torch.zeros(size * size, dtype=torch.float64, device=device)
    count = 0

    for hq, lq in pairs:
        started = perf_counter()
        if hq.ndim != 3 or hq.shape[0] != 3 or hq.shape != lq.shape:
            raise ValueError("HQ and LQ must have the same shape (3, H, W).")

        height, width = hq.shape[-2:]
        if height <= 2 * border or width <= 2 * border:
            raise ValueError("No pixels remain after excluding the border.")

        hq = hq.detach().to(device=device, dtype=torch.float64)
        lq = lq.detach().to(device=device, dtype=torch.float64)
        if not torch.isfinite(hq).all() or not torch.isfinite(lq).all():
            raise ValueError("Images contain NaN or infinity.")

        padded = F.pad(hq, (radius,) * 4, mode='constant' if boundary == 'zero' else boundary)
        regions = [(border, height - border, border, width - border)]
        if edge_only:
            regions = [
                (0, radius, 0, width),
                (height - radius, height, 0, width),
                (radius, height - radius, 0, radius),
                (radius, height - radius, width - radius, width),
            ]

        for channel, (row_start, row_end, col_start, col_end) in (
            (channel, region) for channel in range(3) for region in regions
        ):
            for top in range(row_start, row_end, tile_size):
                bottom = min(top + tile_size, row_end)

                for left in range(col_start, col_end, tile_size):
                    right = min(left + tile_size, col_end)

                    patch = padded[
                        channel : channel + 1, top : bottom + 2 * radius, left : right + 2 * radius
                    ]

                    patches = F.unfold(patch.unsqueeze(0), kernel_size=size)
                    target = lq[channel, top:bottom, left:right].reshape(-1)
                    if accumulator is None:
                        matrix = patches.squeeze(0).transpose(0, 1)
                        matrix = matrix.reshape(-1, size, size).flip((1, 2)).reshape(-1, size * size)
                        gram.addmm_(matrix.T, matrix)
                        rhs.addmv_(matrix.T, target)
                    else:
                        matrix = patches.squeeze(0)
                        accumulator.add(gram, matrix)
                        rhs.addmv_(matrix, target)

        count += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        print(f"  Matrix image {count}: {perf_counter() - started:.1f}s", flush=True)

    if count == 0:
        raise ValueError("No training pairs were provided.")

    if accumulator is not None:
        # Mirror the accumulated triangle, then convert correlation-order
        # coefficients to the convolution order used by apply_kernel().
        gram = gram + gram.T
        gram.diagonal().mul_(0.5)
        gram = gram.flip((0, 1))
        rhs = rhs.flip((0,))

    # Average per-image sums of squared RGB errors, plus gamma * ||k||^2.
    gram.div_(count)
    rhs.div_(count)
    return gram.cpu().numpy(), rhs.cpu().numpy()


def factor_kernel_system(gram, gamma):
    if not np.isfinite(gamma) or gamma < 0:
        raise ValueError("Gamma must be finite and nonnegative.")

    system = gram + gamma * np.eye(gram.shape[0])

    try:
        return cholesky(system, lower=True)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "The kernel system is not numerically positive definite. No extra regularization was added."
        ) from error


def solve_ls(gram, rhs, gamma, factor=None):
    if factor is None:
        factor = factor_kernel_system(gram, gamma)
    return cho_solve((factor, True), rhs)


def solve_nnls(gram, rhs, gamma, factor=None):
    if factor is None:
        factor = factor_kernel_system(gram, gamma)
    target = solve_triangular(factor, rhs, lower=True)
    values, _ = nnls(factor.T, target)
    return values


@torch.no_grad()
def estimate_cluster_kernels(
    dataset,
    prepared,
    size,
    border,
    methods,
    device="cpu",
    tile_size=32,
    gram_backend="gemm",
    cache_dir=None,
    *,
    boundary='zero',
):
    labels = prepared["labels"]
    clusters = sorted(set(labels))
    if clusters != list(range(len(clusters))):
        raise ValueError("Cluster labels must start at zero and be consecutive.")

    solvers = {"ls": solve_ls, "nnls": solve_nnls}
    for method in methods.values():
        if method["solver"] not in solvers:
            raise ValueError(f'Unknown solver: {method["solver"]}')

    results = {name: {"raw_kernels": [], "kernels": [], "error": None} for name in methods}
    cache = (
        NormalEquationCache(
            Path(cache_dir) / boundary if boundary != 'zero' else cache_dir,
            device,
            tile_size,
            gram_backend,
            boundary,
        )
        if cache_dir is not None
        else None
    )
    interior = None
    if cache is not None and boundary == 'replicate' and border == 0 and size > 1:
        interior = NormalEquationCache(
            cache_dir,
            device,
            tile_size,
            gram_backend,
            'zero',
            'c4f3e8cf3a3c1deaca385d620120f67405261411932275f0355d68ba59419587',
        )

    for cluster in clusters:
        indices = [index for index in prepared["train_indices"] if labels[index] == cluster]
        print(
            f"Estimating cluster {cluster}: size={size}, border={border}, images={len(indices)}, device={device}",
            flush=True,
        )

        pairs = (
            [dataset[index] for index in indices]
            if cache is not None
            else (dataset[index] for index in indices)
        )
        started = perf_counter()

        def build():
            if interior is None:
                return build_kernel_system(
                    pairs, size, border, device, tile_size, gram_backend, boundary=boundary
                )
            radius = size // 2
            inner_gram, inner_rhs = interior.get_or_build(
                pairs,
                indices,
                cluster,
                size,
                radius,
                lambda: build_kernel_system(pairs, size, radius, device, tile_size, gram_backend),
            )
            edge_gram, edge_rhs = build_kernel_system(
                pairs, size, border, device, tile_size, gram_backend, boundary=boundary, edge_only=True
            )
            return inner_gram + edge_gram, inner_rhs + edge_rhs

        if cache is None:
            gram, rhs = build()
        else:
            gram, rhs = cache.get_or_build(pairs, indices, cluster, size, border, build)
        print(f"  Matrix complete: {perf_counter() - started:.1f}s", flush=True)
        solutions = {}
        factors = {}

        for name, method in methods.items():
            result = results[name]
            if result["error"] is not None:
                continue

            solver = method["solver"]
            gamma = method["gamma"]
            key = (solver, gamma)

            try:
                if key not in solutions:
                    print(f"  Solving {solver}: gamma={gamma}", flush=True)
                    started = perf_counter()
                    if gamma not in factors:
                        factors[gamma] = factor_kernel_system(gram, gamma)
                    values = solvers[solver](gram, rhs, gamma, factor=factors[gamma])
                    print(f"  Solve complete: {perf_counter() - started:.1f}s", flush=True)
                    raw = torch.from_numpy(values).reshape(size, size)
                    solutions[key] = (raw, postprocess_kernel(raw))

                raw, kernel = solutions[key]
                result["raw_kernels"].append(raw)
                result["kernels"].append(kernel)

            except (ValueError, RuntimeError) as error:
                result["error"] = f"Cluster {cluster}: {error}"
                print(f"Failed: {name}: {error}")

    for result in results.values():
        if result["error"] is None:
            result["raw_kernels"] = torch.stack(result["raw_kernels"])
            result["kernels"] = torch.stack(result["kernels"])
        else:
            result["raw_kernels"] = None
            result["kernels"] = None

    return results
