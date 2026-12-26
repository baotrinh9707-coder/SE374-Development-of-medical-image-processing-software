import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.eval import METHODS
from src.datasets import ORIENTATIONS


def generate_figures(run_dir):
    run_dir = Path(run_dir)
    output = run_dir / "figures"
    output.mkdir(exist_ok=True)
    with (run_dir / "summary.csv").open(encoding="utf-8") as stream:
        summary = list(csv.DictReader(stream))
    for path in sorted(run_dir.glob("example_*.npz")):
        with np.load(path) as case:
            methods = [method for method in ("fbp", "tv", "unet_base", "unet_rot_canon", "arcf_modl_k3") if method in case]
            target = case["reference"].squeeze()
            prediction = case[methods[-1]].squeeze()
            height, width = target.shape
            row, col = np.unravel_index(np.argmax(np.abs(prediction - target)), target.shape)
            radius = max(4, width // 8)
            top, left = max(0, min(height - 2*radius, row-radius)), max(0, min(width - 2*radius, col-radius))
            zoom = np.s_[top:top+2*radius, left:left+2*radius]
            fig, axes = plt.subplots(3, len(methods) + 1, figsize=(2.6*(len(methods)+1), 6.8))
            fig.suptitle(f"{path.stem[8:].replace('_', ' ')} | Start {case['arc'][0]:.0f}°, width {case['arc'][1]:.0f}°")
            for index, key in enumerate(["reference", *methods]):
                image = case[key].squeeze()
                axes[0, index].imshow(image, cmap="gray", vmin=0, vmax=1)
                name = "Rotation-canonical" if key == "unet_rot_canon" else METHODS.get(key, "Reference")
                axes[0, index].set_title(name)
                axes[0, index].add_patch(plt.Rectangle((left, top), 2*radius, 2*radius, fill=False, color="#ffb347"))
                axes[1, index].imshow(image[zoom], cmap="gray", vmin=0, vmax=1)
                error_image = axes[2, index].imshow(abs(image-target), cmap="magma", vmin=0, vmax=0.5)
                for axis in axes[:, index]:
                    axis.set_xticks([])
                    axis.set_yticks([])
            for axis, label in zip(axes[:, 0], ("Image", "Zoom", "Absolute error")):
                axis.set_ylabel(label)
            fig.colorbar(error_image, ax=axes[2].tolist(), fraction=.025, pad=.02)
            fig.savefig(output / f"{path.stem}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
    selected = [row for row in summary if row["scenario"] == "unseen_positions" and row["noise"] == "clean"]
    if selected:
        fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        axis.barh([METHODS[row["method"]] for row in selected], [float(row["missing_error"]) for row in selected])
        axis.invert_yaxis()
        axis.set_xlabel("Relative missing-wedge spectral error")
        fig.savefig(output / "missing_wedge_error.png", dpi=150)
        plt.close(fig)
    if selected and "edge_f1_0" in selected[0]:
        fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        for row in selected:
            scores = [float(row[f"edge_f1_{angle}"]) for angle in ORIENTATIONS]
            axis.plot(ORIENTATIONS, scores, marker="o", label=METHODS[row["method"]])
        axis.set(xlabel="Edge orientation (degrees)", ylabel="Edge F1", xticks=ORIENTATIONS, ylim=(0, 1))
        axis.legend(fontsize=7, ncol=2)
        fig.savefig(output / "orientation_edge_f1.png", dpi=150)
        plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate report plots and qualitative comparisons.")
    parser.add_argument("--run-dir", default="runs/phantom")
    print(generate_figures(parser.parse_args().run_dir))
