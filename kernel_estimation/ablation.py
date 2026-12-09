import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

from kernel_estimation.evaluation import evaluate_and_save
from kernel_estimation.spatial_estimation import estimate_cluster_kernels
from kernel_estimation.kernel_ops import estimation_border, evaluation_border
from kernel_estimation.visualization import plot_elbow, plot_gamma_sensitivity, plot_kernels, plot_method_comparison, plot_size_scores


def get_ablation_context(prepared, config):
    data = {key: prepared[key] for key in ("settings", "image_paths", "labels", "train_indices", "val_indices")}
    data["joint"] = config["joint"]
    data["objective"] = "mean_per_image_sum_squared_error"
    data["evaluation_border"] = evaluation_border(config)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def load_ablation_progress(prepared, config, output_dir):
    path = Path(output_dir) / "ablation" / "selection.json"
    if not path.exists():
        raise FileNotFoundError("Run first: python estimate_kernels.py --ablation methods")
    with path.open(encoding="utf-8") as file:
        progress = json.load(file)
    if progress["context"] != get_ablation_context(prepared, config):
        raise ValueError("Preparation, joint settings or objective changed. Restart with --ablation methods.")
    return progress


def save_ablation_progress(progress, output_dir):
    path = output_dir / "selection.json"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(progress, file, indent=2, allow_nan=False)
    temporary.replace(path)
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["group", "name", "method", "size", "border", "solver", "gamma", "mse", "mse_inner", "evaluation_border", "error"])
        writer.writeheader()
        writer.writerows(progress["rows"])


def select_ablation_result(progress, group, value, output_dir):
    if group not in progress["completed"]:
        raise ValueError(f"Complete --ablation {group} before selecting its result.")
    if value is None:
        raise ValueError(f"Choose a successful {group} result explicitly after reviewing summary.csv and figures.")
    name = str(value)
    matches = [row for row in progress["rows"] if row["group"] == group and row["name"] == name]
    if not matches or matches[0]["error"] is not None:
        raise ValueError(f"No successful result for {group}/{name}. Review {output_dir / 'summary.csv'}.")
    row = matches[0]
    folder = output_dir / group / name
    with (folder / "scores.json").open(encoding="utf-8") as file:
        scores = json.load(file)
    if scores["error"] is not None or any(scores["settings"][key] != row[key] for key in ("method", "size", "border", "solver", "gamma")):
        raise ValueError(f"Saved result no longer matches the selection: {folder}")
    if any(not (folder / name).exists() for name in ("kernels.npy", "raw_kernels.npy", "figures/kernels.png")):
        raise FileNotFoundError(f"Selected result is incomplete: {folder}")
    print(f"[USER CHOICE] {group}={row['name']} | full MSE={row['mse']:.8f}, inner MSE={row['mse_inner']:.8f}", flush=True)
    return row


def run_ablation(dataset, prepared, config, output_dir, stage="methods", method=None, size=None):
    root = Path(output_dir)
    output_dir = root / "ablation"
    output_dir.mkdir(parents=True, exist_ok=True)
    stages = ["methods", "sizes", "gammas"]
    if stage not in stages:
        raise ValueError(f"Unknown ablation stage: {stage}")
    print(f"\n[ABLATION {stages.index(stage) + 1}/{len(stages)}] {stage}", flush=True)
    print("Selection: user choice after reviewing results; no automatic winner.", flush=True)
    print("Choose the method with --method; ablation.method in older YAML files is not used.", flush=True)
    stage_evaluation_border = evaluation_border(config)

    if stage == "methods":
        progress = {"context": get_ablation_context(prepared, config), "completed": [], "selected": {}, "rows": []}
        cases = [{"group": stage, "name": name, "method": name, "size": config["kernel"]["size"], "border": estimation_border(config, config["kernel"]["size"], values["border"], default=values["border"]), "solver": values["solver"], "gamma": config["joint"]["gamma"]} for name, values in config["joint"]["methods"].items()]
        print(f"Fixed: size={config['kernel']['size']}, gamma={config['joint']['gamma']}; comparing methods.", flush=True)
    else:
        progress = load_ablation_progress(prepared, config, root)
        print(f"Previous choices: {progress['selected'] or 'none'}", flush=True)
        selected = progress["selected"]
        if stage == "sizes":
            chosen = select_ablation_result(progress, "methods", method if method is not None else selected.get("method"), output_dir)
            progress["selected"] = {"method": chosen["method"]}
            cases = [{"group": stage, "name": str(value), "method": chosen["method"], "size": value, "border": estimation_border(config, value, chosen["border"]), "solver": chosen["solver"], "gamma": chosen["gamma"]} for value in dict.fromkeys(config["ablation"]["sizes"])]
            print(f"Fixed: method={chosen['method']}, gamma={chosen['gamma']}; one common size for all clusters.", flush=True)
        elif stage == "gammas":
            chosen = select_ablation_result(progress, "sizes", size if size is not None else selected.get("size"), output_dir)
            stage_evaluation_border = chosen["size"] // 2
            progress["selected"] = {"method": chosen["method"], "size": chosen["size"]}
            cases = [{"group": stage, "name": str(float(value)), "method": chosen["method"], "size": chosen["size"], "border": chosen["border"], "solver": chosen["solver"], "gamma": value} for value in dict.fromkeys(config["ablation"]["gammas"])]
            print(f"Fixed: method={chosen['method']}, size={chosen['size']}, estimation border={chosen['border']}; comparing gamma.", flush=True)

    print(f"Evaluation: full image + inner region (border={stage_evaluation_border}).", flush=True)

    # Rerunning a stage invalidates later choices; their old files are not active results.
    previous = stages[:stages.index(stage)]
    progress["completed"] = previous
    progress["rows"] = [row for row in progress["rows"] if row["group"] in previous]
    print(f"Active choices: {progress['selected'] or 'none'}. This stage and later choices are pending.", flush=True)
    print("After ablation, set joint.method, joint.size and joint.gamma in YAML, then run --stage estimate.", flush=True)
    save_ablation_progress(progress, output_dir)

    for name in stages[stages.index(stage):]:
        (output_dir / "figures" / f"{name}.png").unlink(missing_ok=True)
    if stage in ('methods', 'sizes'):
        for name in ('sizes_psnr.png', 'sizes_psnr_by_kernel.png', 'sizes_mse_by_kernel.png'):
            (output_dir / 'figures' / name).unlink(missing_ok=True)
        (output_dir / 'sizes_psnr.csv').unlink(missing_ok=True)

    groups = {}
    for case in cases:
        groups.setdefault((case["size"], case["border"]), []).append(case)
    started = perf_counter()
    done = 0
    for number, ((kernel_size, border), selected_cases) in enumerate(groups.items(), 1):
        methods = {f'{case["group"]}/{case["name"]}': case for case in selected_cases}
        print(f"\n[COMPUTE {number}/{len(groups)}] size={kernel_size}, border={border}; shared G/q per cluster for {len(methods)} condition(s).", flush=True)
        for case in selected_cases:
            print(f"  {case['group']}/{case['name']}: method={case['method']}, solver={case['solver']}, gamma={case['gamma']}", flush=True)
        results = estimate_cluster_kernels(
            dataset, prepared, kernel_size, border, methods, config["runtime"]["device"],
            tile_size=config['runtime'].get('kernel_tile_size', 32),
            gram_backend=config['runtime'].get('kernel_gram_backend', 'gemm'),
            cache_dir=(root / 'cache' / 'normal_equations'
                       if config['runtime'].get('kernel_system_cache', True) else None))

        for name, case in methods.items():
            result = results[name]
            folder = output_dir / name
            done += 1
            print(f"[EVALUATE {done}/{len(cases)}] {name}", flush=True)
            mse, mse_inner = evaluate_and_save(dataset, prepared, result, case, folder, evaluation_border=stage_evaluation_border)
            if result["error"] is None:
                for path in plot_kernels(result["kernels"], output_dir=folder / "figures", scale="peak"):
                    print(f"Saved: {path}", flush=True)
                print(f"[RESULT] {name}: full={mse:.8f}, inner={mse_inner:.8f}", flush=True)
            else:
                print(f"[FAILED] {name}: {result['error']}", flush=True)
            progress["rows"].append({**case, "mse": mse, "mse_inner": mse_inner, "evaluation_border": stage_evaluation_border, "error": result["error"]})
            save_ablation_progress(progress, output_dir)

    plot = {"methods": plot_method_comparison, "sizes": plot_elbow, "gammas": plot_gamma_sensitivity}[stage]
    if stage == 'sizes':
        path = plot(progress['rows'], output_dir / 'figures', sizes=config['ablation']['sizes'])
        for saved in plot_size_scores(progress['rows'], output_dir / 'figures', sizes=config['ablation']['sizes']):
            print(f'Saved: {saved}', flush=True)
    else:
        path = plot(progress["rows"], output_dir / "figures")
    progress["completed"].append(stage)
    save_ablation_progress(progress, output_dir)
    print(f"\n[DONE] {stage}: {perf_counter() - started:.1f}s | graph: {path}", flush=True)
    print(f"Summary: {output_dir / 'summary.csv'} | choices: {output_dir / 'selection.json'}", flush=True)
    print("This stage has not been selected yet. Review full/inner MSE, per-cluster scores and kernel figures.", flush=True)
    commands = {"methods": "--ablation sizes --method <method>", "sizes": "--ablation gammas --size <size>", "gammas": "--stage estimate"}
    if stage == "gammas":
        print("[CONFIG] Set joint.method, joint.size and joint.gamma to your choices in config/kernel_estimation/default.yaml. Keep kernel.size unchanged to reuse prepare.pt.", flush=True)
    print(f"[NEXT] python estimate_kernels.py {commands[stage]}", flush=True)
    failed = [row for row in progress["rows"] if row["group"] == stage and row["error"] is not None]
    if failed:
        print(f"[WARNING] {len(failed)} condition(s) failed. Only successful results can be selected.", flush=True)
    return progress["rows"]
