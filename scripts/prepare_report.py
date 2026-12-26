import argparse
import csv
import math
import shutil
from pathlib import Path

from scripts.eval import METHODS
from scripts.make_report_figs import generate_figures
from src.experiment import load_config, read_config
from src.models import LEARNED


DISPLAY_NAMES = {
    "unet_rot_canon": "Rotation-canonical + DC",
    "unet_film_fourier": "U-Net + FiLM + Fourier",
}


def format_score(value, digits):
    number = float(value)
    return f"{number:.{digits}f}" if math.isfinite(number) else "--"


def write_table(path, headers, rows):
    end = r" \\" + "\n"
    with path.open("w", encoding="utf-8") as stream:
        stream.write("\\begin{tabular}{@{}l" + "r" * (len(headers) - 1) + "@{}}\n\\toprule\n")
        stream.write(" & ".join(headers) + end + "\\midrule\n")
        for row in rows:
            stream.write(" & ".join(row) + end)
        stream.write("\\bottomrule\n\\end{tabular}\n")


def prepare_report(run_dir, output):
    run_dir, output = Path(run_dir), Path(output)
    config = read_config(run_dir)
    dataset = config["dataset"]
    config_path = Path(__file__).resolve().parents[1] / "configs" / f"{dataset}.yaml"
    official = load_config(config_path)
    fields = ("size", "views", "train_count", "validation_count", "test_count", "epochs")
    if any(config[key] != official[key] for key in fields):
        raise ValueError("Report tables require the full dataset profile. Use summary.csv for pilot results.")
    checkpoint_dir = run_dir / "checkpoints"
    if any(not (checkpoint_dir / f"{variant}.pt").is_file() for variant in LEARNED):
        raise FileNotFoundError("The report requires all five learned checkpoints.")
    with (run_dir / "summary.csv").open(encoding="utf-8") as stream:
        summary = {(row["scenario"], row["noise"], row["method"]): row for row in csv.DictReader(stream)}
    scenarios = ("unseen_positions", "unseen_width_90")
    expected = {(scenario, noise, method) for scenario in scenarios for noise in ("clean", "poisson") for method in METHODS}
    if any(key not in summary or int(summary[key]["samples"]) != config["test_count"] for key in expected):
        raise ValueError("Evaluate all seven methods on every required scenario before exporting the report.")
    primary, secondary = [], []
    for method, label in METHODS.items():
        name = DISPLAY_NAMES.get(method, label)
        main = summary[("unseen_positions", "clean", method)]
        primary.append([name, format_score(main["psnr"], 2), format_score(main["ssim"], 3),
                        format_score(main["reprojection_error"], 3), format_score(main["visible_error"], 3),
                        format_score(main["missing_error"], 3)])
        width = summary[("unseen_width_90", "clean", method)]
        noisy = summary[("unseen_positions", "poisson", method)]
        both = summary[("unseen_width_90", "poisson", method)]
        secondary.append([name, *[format_score(row["psnr"], 2) for row in (width, noisy, both)]])
    figures = generate_figures(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / f"{dataset}_primary.tex", ["Method", "PSNR", "SSIM", "Reproj.", "Vis.", "Miss."], primary)
    write_table(output / f"{dataset}_secondary.tex", ["Method", "Width", "Position + noise", "Width + noise"], secondary)
    proposed = summary[("unseen_positions", "clean", "arcf_modl_k3")]
    baseline = summary[("unseen_positions", "clean", "fbp")]
    dataset_name = "the orientation phantoms" if dataset == "phantom" else "LoDoPaB-CT"
    abstract = (f"On {dataset_name} with clean measurements and unseen arc positions, "
                f"ArcF-MoDL reached {format_score(proposed['psnr'], 2)}~dB PSNR "
                f"and FBP reached {format_score(baseline['psnr'], 2)}~dB.\n")
    (output / f"{dataset}_abstract.tex").write_text(abstract, encoding="utf-8")
    for name in ("example_unseen_positions_clean.png", "missing_wedge_error.png", "orientation_edge_f1.png"):
        if (figures / name).is_file():
            shutil.copyfile(figures / name, output / f"{dataset}_{name}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare LaTeX tables and figures from a completed full run.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", default="report/results", type=Path)
    args = parser.parse_args()
    print(prepare_report(args.run_dir, args.output))
