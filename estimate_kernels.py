import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from joblib import cpu_count
from threadpoolctl import threadpool_limits

from kernel_estimation.data import save_assignments, split_dataset
from kernel_estimation.evaluation import evaluate_and_save
from kernel_estimation.fft_estimation import FFT_ESTIMATION_METHOD, estimate_kernel_fft
from kernel_estimation.kernel_ops import estimation_border
from kernel_estimation.spatial_estimation import estimate_cluster_kernels
from kernel_estimation.visualization import plot_kernels
from utils.utils_config import load_config


def configure_runtime(runtime):
    device = runtime["device"]
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            print("CUDA is unavailable; using CPU.", flush=True)
            device = torch.device("cpu")
        else:
            try:
                torch.empty(1, dtype=torch.float64, device=device)
                torch.cuda.synchronize(device)
            except RuntimeError as error:
                print(f"CUDA initialization failed; using CPU: {error}", flush=True)
                device = torch.device("cpu")

    available = max(1, cpu_count(only_physical_cores=True))
    threads = runtime["num_threads"]
    threads = min(8, available) if threads == "auto" else min(threads, available)
    torch.set_num_threads(threads)
    runtime["device"] = str(device)
    runtime["num_threads"] = threads
    print(f"Runtime: device={device}, CPU threads={threads}, available CPU cores={available}", flush=True)


def get_prepare_settings(config):
    return {
        "size": config["kernel"]["size"],
        "initial": {**config["initial"], "method": FFT_ESTIMATION_METHOD},
        "clustering": config["clustering"],
        "train_ratio": config["dataset"]["train_ratio"],
        "seed": config["runtime"]["seed"],
        "dtype": config["runtime"]["dtype"],
    }


def load_prepare_results(dataset, config, output_dir, *, allow_legacy=False):
    path = output_dir / "prepare.pt"

    if not path.exists():
        raise FileNotFoundError("Run first: python estimate_kernels.py --stage prepare")

    prepared = torch.load(path, map_location="cpu", weights_only=True)
    paths = [[str(hq.resolve()), str(lq.resolve())] for hq, lq in dataset.image_paths]

    settings = get_prepare_settings(config)
    legacy_settings = {**settings, "initial": config["initial"]}
    if prepared["image_paths"] != paths:
        raise ValueError("Preparation settings or image paths changed. Use a different experiment.name.")
    if prepared["settings"] != settings:
        if prepared["settings"] != legacy_settings:
            raise ValueError("Preparation settings or image paths changed. Use a different experiment.name.")
        if not allow_legacy:
            raise ValueError("Run --stage prepare to refresh the initial kernels for gradient-domain FFT.")

    indices = prepared["train_indices"] + prepared["val_indices"]

    if sorted(indices) != list(range(len(dataset))) or len(prepared["labels"]) != len(dataset):
        raise ValueError("Saved preparation has invalid labels or split indices.")

    print(f"Loaded: {path}")
    return prepared


@torch.no_grad()
def run_prepare(dataset, config, output_dir):
    path = output_dir / "prepare.pt"
    assignments = output_dir / "assignments.csv"
    previous = load_prepare_results(dataset, config, output_dir, allow_legacy=True) if path.exists() else None

    if previous is not None and previous["settings"] == get_prepare_settings(config):
        prepared = previous

    else:
        if previous is None and assignments.exists():
            raise FileExistsError(
                "assignments.csv exists without prepare.pt. Use a different experiment.name."
            )

        from kernel_estimation.clustering import cluster_kernels

        device = torch.device(config["runtime"]["device"])
        dtype = {"float32": torch.float32, "float64": torch.float64}[config["runtime"]["dtype"]]
        raw_kernels, kernels = [], []

        for index in range(len(dataset)):
            hq, lq = dataset[index]
            hq = hq.to(device=device, dtype=dtype)
            lq = lq.to(device=device, dtype=dtype)

            raw, kernel = estimate_kernel_fft(hq, lq, config["kernel"]["size"], config["initial"]["gamma"])
            raw_kernels.append(raw.cpu())
            kernels.append(kernel.cpu())

            print(f"FFT [{index + 1}/{len(dataset)}]: {dataset.image_paths[index][0].stem}")

        raw_kernels = torch.stack(raw_kernels)
        kernels = torch.stack(kernels)

        settings = config["clustering"]
        labels, centers = cluster_kernels(
            kernels,
            settings["n_clusters"],
            config["runtime"]["seed"],
            settings["n_init"],
            settings["max_iter"],
        )
        train_indices, val_indices = split_dataset(
            labels, config["dataset"]["train_ratio"], config["runtime"]["seed"]
        )

        prepared = {
            "settings": get_prepare_settings(config),
            "image_paths": [[str(hq.resolve()), str(lq.resolve())] for hq, lq in dataset.image_paths],
            "image_ids": [hq.stem for hq, lq in dataset.image_paths],
            "raw_kernels": raw_kernels,
            "kernels": kernels,
            "centers": torch.as_tensor(centers),
            "labels": labels.tolist(),
            "train_indices": train_indices,
            "val_indices": val_indices,
        }

        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_dir) as directory:
            temporary = Path(directory)
            if previous is not None:
                for key in ("image_ids", "labels", "train_indices", "val_indices"):
                    if previous[key] != prepared[key]:
                        raise ValueError("Gradient FFT changed assignments. Use a different experiment.name.")
                if assignments.exists():
                    comparison = save_assignments(
                        dataset, prepared["labels"], train_indices, val_indices, temporary
                    )
                    if comparison.read_bytes() != assignments.read_bytes():
                        raise ValueError(
                            "Existing assignments.csv differs from the gradient FFT assignments."
                        )
            torch.save(prepared, temporary / path.name)
            (temporary / path.name).replace(path)
        print(f"Saved: {path}")

    if not assignments.exists():
        saved = save_assignments(
            dataset, prepared["labels"], prepared["train_indices"], prepared["val_indices"], output_dir
        )
        print(f"Saved: {saved}")

    for saved in plot_kernels(
        prepared["kernels"],
        output_dir=output_dir / "prepare_figures",
        labels=prepared["labels"],
        scale="peak",
    ):
        print(f"Saved: {saved}")

    print(f'Train: {len(prepared["train_indices"])}, validation: {len(prepared["val_indices"])}')

    return prepared


def get_estimate_output_dir(config, output_dir):
    joint = config["joint"]
    method = joint.get("method", "nnls_full")
    size = joint.get("size", config["kernel"]["size"])
    gamma = str(float(joint["gamma"]))
    if gamma.endswith(".0"):
        gamma = gamma[:-2]
    return Path(output_dir) / "kernels" / f"{method}_{size}x{size}_gamma{gamma}_{joint['boundary']}"


def run_estimate(dataset, prepared, config, output_dir, result_dir=None):
    size = config["joint"].get("size", config["kernel"]["size"])
    name = config["joint"].get("method", "nnls_full")
    method = config["joint"]["methods"][name]

    settings = {
        "name": name,
        "size": size,
        "border": estimation_border(config, size, method["border"]),
        "solver": method["solver"],
        "gamma": config["joint"]["gamma"],
        "boundary": config["joint"]["boundary"],
    }

    folder = Path(result_dir) if result_dir is not None else get_estimate_output_dir(config, output_dir)
    folder.mkdir(parents=True, exist_ok=False)
    print(
        f"Estimate: {name}, size={size}, gamma={settings['gamma']}, border={settings['border']}", flush=True
    )
    print(f"Output: {folder}", flush=True)

    results = estimate_cluster_kernels(
        dataset,
        prepared,
        size,
        settings["border"],
        {name: settings},
        config["runtime"]["device"],
        tile_size=config['runtime'].get('kernel_tile_size', 32),
        gram_backend=config['runtime'].get('kernel_gram_backend', 'gemm'),
        boundary=settings["boundary"],
        cache_dir=(
            Path(output_dir) / 'cache' / 'normal_equations'
            if config['runtime'].get('kernel_system_cache', True)
            else None
        ),
    )
    result = results[name]

    evaluate_and_save(dataset, prepared, result, settings, folder, evaluation_border=size // 2)

    if result["error"] is not None:
        raise RuntimeError(result["error"])

    for path in plot_kernels(result["kernels"], output_dir=folder / "figures", scale="peak"):
        print(f"Saved: {path}")


def validate_config(config, mode):
    required = [
        "experiment.output_dir",
        "experiment.name",
        "dataset.hq_dir",
        "dataset.lq_dir",
        "dataset.extension",
        "dataset.train_ratio",
        "runtime.seed",
        "runtime.num_threads",
        "runtime.dtype",
        "runtime.device",
        "kernel.size",
        "initial.gamma",
        "clustering.n_clusters",
        "clustering.n_init",
        "clustering.max_iter",
    ]

    if mode != "prepare":
        required.extend(["joint.gamma", "joint.boundary"])
        method = config["joint"]["method"]
        required.extend([f"joint.methods.{method}.solver", f"joint.methods.{method}.border"])

    for path in required:
        value = config
        for key in path.split("."):
            if not isinstance(value, dict) or key not in value or value[key] is None:
                raise ValueError(f"{mode}: missing config item: {path}")
            value = value[key]

    if config["dataset"]["extension"] != ".png":
        raise ValueError("dataset.extension must be .png.")
    if config["runtime"]["dtype"] not in ("float32", "float64"):
        raise ValueError("runtime.dtype must be float32 or float64.")
    device = config["runtime"]["device"]
    if device != "auto":
        try:
            device = torch.device(device)
        except (TypeError, RuntimeError, ValueError) as error:
            raise ValueError("runtime.device must be auto, cpu, cuda or cuda:N.") from error

        if device.type not in ("cpu", "cuda"):
            raise ValueError("runtime.device must be auto, cpu, cuda or cuda:N.")

    threads = config["runtime"]["num_threads"]
    if threads != "auto" and (type(threads) is not int or threads < 1):
        raise ValueError("runtime.num_threads must be auto or a positive integer.")
    tile_size = config['runtime'].get('kernel_tile_size', 32)
    if type(tile_size) is not int or tile_size < 1:
        raise ValueError('runtime.kernel_tile_size must be a positive integer.')
    if config['runtime'].get('kernel_gram_backend', 'gemm') not in ('auto', 'gemm', 'syrk'):
        raise ValueError('runtime.kernel_gram_backend must be auto, gemm or syrk.')
    if type(config['runtime'].get('kernel_system_cache', True)) is not bool:
        raise ValueError('runtime.kernel_system_cache must be true or false.')
    if mode != "prepare" and config["joint"]["boundary"] not in ("zero", "replicate"):
        raise ValueError("joint.boundary must be zero or replicate.")
    if mode in ("estimate", "overall"):
        size = config["joint"].get("size", config["kernel"]["size"])
        if type(size) is not int or size <= 0 or size % 2 == 0:
            raise ValueError("joint.size must be a positive odd integer.")
        gamma = config["joint"]["gamma"]
        if (
            isinstance(gamma, bool)
            or not isinstance(gamma, (int, float))
            or not math.isfinite(gamma)
            or gamma < 0
        ):
            raise ValueError("joint.gamma must be finite and nonnegative.")

        estimation_border(config, size, config["joint"]["methods"][method]["border"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "estimate", "overall"], default="overall")
    parser.add_argument("--method", choices=["ls_full", "nnls_full"])
    parser.add_argument("--size", type=int, help="Joint kernel size.")
    parser.add_argument("--boundary", choices=["replicate", "zero"])
    parser.add_argument("--gamma", type=float, help="Joint regularization for estimate/overall.")
    parser.add_argument("--device", help="Runtime device: auto, cpu, cuda or cuda:N.")
    parser.add_argument(
        "--output-dir",
        help="New directory containing kernels.npy and scores.json for estimate/overall; relative to the project root. Preparation is loaded from the configured experiment.",
    )
    args = parser.parse_args()
    mode = args.stage
    estimating = mode in ("estimate", "overall")
    for name in ("method", "size", "gamma", "boundary", "output_dir"):
        if getattr(args, name) is not None and not estimating:
            parser.error(f"--{name.replace('_', '-')} requires --stage estimate/overall.")

    root = Path(__file__).resolve().parent
    try:
        config = load_config(root / "config" / "kernel_estimation" / "default.yaml")
        if estimating:
            for name in ("method", "size", "gamma", "boundary"):
                if getattr(args, name) is not None:
                    config.setdefault("joint", {})[name] = getattr(args, name)

        if args.device is not None:
            config["runtime"]["device"] = args.device
        validate_config(config, mode)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    output_dir = root / config["experiment"]["output_dir"] / config["experiment"]["name"]
    result_dir = None
    if args.output_dir is not None:
        result_dir = root / args.output_dir
    elif estimating:
        result_dir = get_estimate_output_dir(config, output_dir)

    if result_dir is not None and result_dir.exists():
        parser.error(f"Output directory already exists: {result_dir}. Choose a new --output-dir.")

    if mode == "estimate" and not (output_dir / "prepare.pt").exists():
        parser.error("Run first: python estimate_kernels.py --stage prepare")

    from datasets.build_dataset import build_paired_dataset

    torch.manual_seed(config["runtime"]["seed"])
    configure_runtime(config["runtime"])

    with threadpool_limits(limits=config["runtime"]["num_threads"]):
        dataset = build_paired_dataset(root / config["dataset"]["hq_dir"], root / config["dataset"]["lq_dir"])

        if mode in ("prepare", "overall"):
            prepared = run_prepare(dataset, config, output_dir)
        else:
            prepared = load_prepare_results(dataset, config, output_dir)

        if mode in ("estimate", "overall"):
            run_estimate(dataset, prepared, config, output_dir, result_dir=result_dir)


if __name__ == "__main__":
    main()
