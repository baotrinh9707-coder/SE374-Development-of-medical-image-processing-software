import argparse
import csv
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.baselines import iterative_tv
from src.datasets import make_dataset, poisson_sinogram
from src.experiment import TEST_ARCS, generator, load_checkpoint, read_config, select_device
from src.geometry import ParallelBeam
from src.metrics import measure
from src.models import LABELS, LEARNED


METHODS = {"fbp": "FBP", "tv": "Iterative TV", **LABELS}


def write_rows(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["scenario"], row["noise"], row["method"])].append(row)
    metrics = list(rows[0])[6:]
    result = []
    for (scenario, noise, method), members in groups.items():
        averages = {}
        for metric in metrics:
            values = [row[metric] for row in members if math.isfinite(row[metric])]
            averages[metric] = sum(values) / len(values) if values else float("nan")
        result.append(dict(scenario=scenario, noise=noise, method=method, samples=len(members), **averages))
    return result


def export_latex(path, summary):
    metrics = ("psnr", "ssim", "reprojection_error", "visible_error", "missing_error")
    with Path(path).open("w", encoding="utf-8") as stream:
        for scenario, noise in dict.fromkeys((row["scenario"], row["noise"]) for row in summary):
            stream.write(f"% {scenario}, {noise}\n\\begin{{tabular}}{{lrrrrr}}\n\\toprule\n")
            stream.write("Method & PSNR & SSIM & Reproj. & Vis. & Miss. " + r"\\" + "\n\\midrule\n")
            for row in summary:
                if (row["scenario"], row["noise"]) == (scenario, noise):
                    method = METHODS[row["method"]]
                    values = " & ".join(f"{row[key]:.3f}" for key in metrics)
                    stream.write(f"{method} & {values} " + r"\\" + "\n")
            stream.write("\\bottomrule\n\\end{tabular}\n\n")


@torch.no_grad()
def evaluate(run_dir, device="auto", variants=LEARNED, *, narrow=False, data_root=None):
    run_dir = Path(run_dir)
    config = read_config(run_dir)
    if data_root is not None:
        config["data_root"] = str(data_root)
    device = select_device(device)
    dataset = make_dataset(config, "test")
    loader = DataLoader(dataset, batch_size=config["batch_size"])
    models = {variant: load_checkpoint(run_dir, variant, device) for variant in variants}
    methods = ("fbp", "tv", *models)
    example_method = "arcf_modl_k3" if "arcf_modl_k3" in models else methods[-1]
    scenarios = TEST_ARCS if narrow else {name: arcs for name, arcs in TEST_ARCS.items() if name != "narrow_width_45"}
    rows = []
    for scenario, options in scenarios.items():
        for noise in ("clean", "poisson"):
            rng = generator(device, config["seed"] + 100)
            step = 0
            worst = -math.inf
            for target in loader:
                indices = range(step, step + len(target))
                arcs = torch.tensor([options[index % len(options)] for index in indices], dtype=torch.float32, device=device)
                target = target.to(device)
                op = ParallelBeam(config["size"], arcs, config["views"])
                measured = op.forward(target)
                if noise == "poisson":
                    measured = poisson_sinogram(measured, config["photons"], rng)
                predictions = {}
                for name in methods:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    if name == "fbp":
                        fbp = op.fbp(measured)
                        result = fbp
                    elif name == "tv":
                        result = iterative_tv(fbp, measured, op, config["tv_weight"], config["tv_iterations"])
                    else:
                        result = models[name](fbp, measured, op)
                    result = result.clamp(0, 1)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ms = 1000 * (time.perf_counter() - start) / len(target)
                    if name == "fbp":
                        fbp_ms = ms
                    else:
                        ms += fbp_ms
                    values = measure(result, target, measured, op, edges=config["dataset"] == "phantom")
                    values = {key: value.cpu().tolist() for key, value in values.items()}
                    predictions[name] = result
                    for item, index in enumerate(indices):
                        start_angle, width = options[index % len(options)]
                        rows.append(dict(scenario=scenario, noise=noise, method=name, sample=index,
                                         start_deg=start_angle, width_deg=width, runtime_ms=ms,
                                         **{key: vals[item] for key, vals in values.items()}))
                    if name == example_method:
                        case_errors = np.nan_to_num(values["missing_error"], nan=-np.inf)
                candidate = int(case_errors.argmax())
                if case_errors[candidate] > worst or step == 0:
                    worst = case_errors[candidate]
                    example = {"reference": target, "sinogram": measured, "arc": arcs, **predictions}
                    np.savez_compressed(run_dir / f"example_{scenario}_{noise}.npz", sample_index=step + candidate,
                                        **{key: value[candidate].cpu().numpy() for key, value in example.items()})
                step += len(target)
            print(f"Evaluated {scenario} / {noise}: {step} slices per method", flush=True)
    write_rows(run_dir / "metrics.csv", rows)
    summary = summarize(rows)
    write_rows(run_dir / "summary.csv", summary)
    export_latex(run_dir / "tables.tex", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate matched limited-angle CT cases.")
    parser.add_argument("--run-dir", default="runs/phantom")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--variants", nargs="*", choices=LEARNED, default=LEARNED)
    parser.add_argument("--narrow", action="store_true", help="Also evaluate 45-degree arcs.")
    parser.add_argument("--data-root", type=Path, help="Location of the LoDoPaB-CT files on this machine.")
    args = parser.parse_args()
    evaluate(args.run_dir, args.device, args.variants, narrow=args.narrow, data_root=args.data_root)


if __name__ == "__main__":
    main()
