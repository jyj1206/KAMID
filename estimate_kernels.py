import argparse
import math
from pathlib import Path

import torch
from joblib import cpu_count
from threadpoolctl import threadpool_limits

from kernel_estimation.data import save_assignments, split_dataset
from kernel_estimation.evaluation import evaluate_and_save
from kernel_estimation.fft_estimation import estimate_kernel_fft
from kernel_estimation.spatial_estimation import estimate_cluster_kernels
from kernel_estimation.kernel_ops import estimation_border, evaluation_border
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
    # Avoid excessive thread overhead for the small matrix tiles.
    threads = min(8, available) if threads == "auto" else min(threads, available)
    torch.set_num_threads(threads)
    runtime["device"] = str(device)
    runtime["num_threads"] = threads
    print(f"Runtime: device={device}, CPU threads={threads}, available CPU cores={available}", flush=True)


def get_prepare_settings(config):
    return {
        "size": config["kernel"]["size"],
        "initial": config["initial"],
        "clustering": config["clustering"],
        "train_ratio": config["dataset"]["train_ratio"],
        "seed": config["runtime"]["seed"],
        "dtype": config["runtime"]["dtype"],
    }


def load_prepare_results(dataset, config, output_dir):
    path = output_dir / "prepare.pt"

    if not path.exists():
        raise FileNotFoundError("Run first: python estimate_kernels.py --stage prepare")

    prepared = torch.load(path, map_location="cpu", weights_only=True)
    paths = [[str(hq.resolve()), str(lq.resolve())] for hq, lq in dataset.image_paths]

    if prepared["settings"] != get_prepare_settings(config) or prepared["image_paths"] != paths:
        raise ValueError("Preparation settings or image paths changed. Use a different experiment.name.")

    indices = prepared["train_indices"] + prepared["val_indices"]

    if sorted(indices) != list(range(len(dataset))) or len(prepared["labels"]) != len(dataset):
        raise ValueError("Saved preparation has invalid labels or split indices.")

    print(f"Loaded: {path}")
    return prepared


@torch.no_grad()
def run_prepare(dataset, config, output_dir):
    path = output_dir / "prepare.pt"

    if path.exists():
        prepared = load_prepare_results(dataset, config, output_dir)

    else:
        if (output_dir / "assignments.csv").exists():
            raise FileExistsError("assignments.csv exists without prepare.pt. Use a different experiment.name.")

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
        labels, centers = cluster_kernels(kernels, settings["n_clusters"], config["runtime"]["seed"], settings["n_init"], settings["max_iter"])
        train_indices, val_indices = split_dataset(labels, config["dataset"]["train_ratio"], config["runtime"]["seed"])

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
        temporary = output_dir / "prepare.tmp"

        torch.save(prepared, temporary)
        temporary.replace(path)
        print(f"Saved: {path}")

    if not (output_dir / "assignments.csv").exists():
        saved = save_assignments(dataset, prepared["labels"], prepared["train_indices"], prepared["val_indices"], output_dir)
        print(f"Saved: {saved}")

    for saved in plot_kernels(prepared["kernels"], output_dir=output_dir / "prepare_figures", labels=prepared["labels"], scale="peak"):
        print(f"Saved: {saved}")

    print(f'Train: {len(prepared["train_indices"])}, validation: {len(prepared["val_indices"])}')

    return prepared


def get_estimate_output_dir(config, output_dir):
    joint = config["joint"]
    method = joint.get("method", "nnls_inner")
    size = joint.get("size", config["kernel"]["size"])
    gamma = str(float(joint["gamma"]))
    if gamma.endswith(".0"):
        gamma = gamma[:-2]
    return Path(output_dir) / "kernels" / f"{method}_{size}x{size}_gamma{gamma}"


def run_estimate(dataset, prepared, config, output_dir, result_dir=None):
    size = config["joint"].get("size", config["kernel"]["size"])
    name = config["joint"].get("method", "nnls_inner")
    method = config["joint"]["methods"][name]

    settings = {
        "name": name,
        "size": size,
        "border": estimation_border(config, size, method["border"]),
        "solver": method["solver"],
        "gamma": config["joint"]["gamma"],
    }

    folder = Path(result_dir) if result_dir is not None else get_estimate_output_dir(config, output_dir)
    # Reserve the destination before computing; never replace an existing result.
    folder.mkdir(parents=True, exist_ok=False)
    print(f"Estimate: {name}, size={size}, gamma={settings['gamma']}, border={settings['border']}", flush=True)
    print(f"Output: {folder}", flush=True)

    results = estimate_cluster_kernels(
        dataset, prepared, size, settings["border"], {name: settings}, config["runtime"]["device"],
        tile_size=config['runtime'].get('kernel_tile_size', 32),
        gram_backend=config['runtime'].get('kernel_gram_backend', 'gemm'),
        cache_dir=(Path(output_dir) / 'cache' / 'normal_equations'
                   if config['runtime'].get('kernel_system_cache', True) else None))
    result = results[name]

    evaluate_and_save(dataset, prepared, result, settings, folder, evaluation_border=size // 2)

    if result["error"] is not None:
        raise RuntimeError(result["error"])

    for path in plot_kernels(result["kernels"], output_dir=folder / "figures", scale="peak"):
        print(f"Saved: {path}")


def validate_config(config, mode):
    required = [
        "experiment.output_dir", "experiment.name",
        "dataset.hq_dir", "dataset.lq_dir", "dataset.extension", "dataset.train_ratio",
        "runtime.seed", "runtime.num_threads", "runtime.dtype", "runtime.device",
        "kernel.size", "initial.gamma",
        "clustering.n_clusters", "clustering.n_init", "clustering.max_iter",
    ]

    if mode != "prepare":
        required.extend(["joint.gamma", "joint.boundary"])
        names = ["ls_full", "ls_inner", "nnls_inner"] if mode == "ablation" else [config["joint"].get("method", "nnls_inner")]
        for name in names:
            required.extend([f"joint.methods.{name}.solver", f"joint.methods.{name}.border"])

    if mode == "ablation":
        required.extend(["ablation.sizes", "ablation.gammas"])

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
    if mode != "prepare" and config["joint"]["boundary"] != "zero":
        raise ValueError("joint.boundary must be zero.")
    if mode in ("estimate", "overall"):
        size = config["joint"].get("size", config["kernel"]["size"])
        if type(size) is not int or size <= 0 or size % 2 == 0:
            raise ValueError("joint.size must be a positive odd integer.")
        gamma = config["joint"]["gamma"]
        if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or gamma < 0:
            raise ValueError("joint.gamma must be finite and nonnegative.")

    if mode == "ablation":
        methods = config["joint"]["methods"]
        for name, method in methods.items():
            for key in ("solver", "border"):
                if not isinstance(method, dict) or key not in method or method[key] is None:
                    raise ValueError(f"ablation: missing config item: joint.methods.{name}.{key}")
        for key in ("sizes", "gammas"):
            if not isinstance(config["ablation"][key], list) or not config["ablation"][key]:
                raise ValueError(f"ablation.{key} must be a nonempty list.")

    if mode != "prepare":
        sizes = ([config['kernel']['size'], *config['ablation']['sizes']] if mode == 'ablation'
                 else [config['joint'].get('size', config['kernel']['size'])])
        if any(type(size) is not int or size < 1 or size % 2 == 0 for size in sizes):
            raise ValueError('Kernel sizes must be positive odd integers.')
        if mode == 'ablation' and evaluation_border(config) < max(sizes) // 2:
            raise ValueError('evaluation.border must cover the largest kernel radius.')
        for name in names:
            for size in sizes:
                estimation_border(config, size, config['joint']['methods'][name]['border'])


def main():
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--stage", choices=["prepare", "estimate", "overall"], default="overall")
    options.add_argument("--ablation", nargs="?", const="methods", choices=["methods", "sizes", "gammas"], help="Run one ablation step; default: methods. Select conditions manually between steps.")
    parser.add_argument("--method", choices=["ls_full", "ls_inner", "nnls_inner"], help="Estimation method, or method selected for --ablation sizes.")
    parser.add_argument("--size", type=int, help="Joint estimation size (does not change preparation), or size selected for --ablation gammas.")
    parser.add_argument("--gamma", type=float, help="Joint regularization for estimate/overall.")
    parser.add_argument("--device", help="Runtime device: auto, cpu, cuda or cuda:N.")
    parser.add_argument("--output-dir", help="New directory containing kernels.npy and scores.json for estimate/overall; relative to the project root. Preparation is loaded from the configured experiment.")
    args = parser.parse_args()
    mode = "ablation" if args.ablation else args.stage
    estimating = mode in ("estimate", "overall")
    for name, stage in (("method", "sizes"), ("size", "gammas")):
        if getattr(args, name) is not None and not estimating and args.ablation != stage:
            parser.error(f"--{name} requires --stage estimate/overall or --ablation {stage}.")
    for name in ("gamma", "output_dir"):
        if getattr(args, name) is not None and not estimating:
            parser.error(f"--{name.replace('_', '-')} requires --stage estimate/overall.")

    root = Path(__file__).resolve().parent
    try:
        config = load_config(root / "config" / "kernel_estimation" / "default.yaml")
        if estimating:
            for name in ("method", "size", "gamma"):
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

    if mode in ("estimate", "ablation") and not (output_dir / "prepare.pt").exists():
        parser.error("Run first: python estimate_kernels.py --stage prepare")

    from datasets.build_dataset import build_dataset

    torch.manual_seed(config["runtime"]["seed"])
    configure_runtime(config["runtime"])

    with threadpool_limits(limits=config["runtime"]["num_threads"]):
        dataset = build_dataset(root / config["dataset"]["hq_dir"], root / config["dataset"]["lq_dir"])

        if mode in ("prepare", "overall"):
            prepared = run_prepare(dataset, config, output_dir)
        else:
            prepared = load_prepare_results(dataset, config, output_dir)

        if mode in ("estimate", "overall"):
            run_estimate(dataset, prepared, config, output_dir, result_dir=result_dir)
        elif mode == "ablation":
            from kernel_estimation.ablation import run_ablation

            try:
                run_ablation(dataset, prepared, config, output_dir, args.ablation, args.method, args.size)
            except (FileNotFoundError, ValueError) as error:
                parser.error(str(error))


if __name__ == "__main__":
    main()
