"""Generate the illustration figures used by the slides and the report.

Phantoms, 2D parallel-beam Radon transform and filtered back projection (FBP)
with scikit-image, for full and limited-angle scan arcs.

Usage (from the SE374 folder):
    pip install numpy scikit-image matplotlib
    python report/scripts/make_figures.py

Output: report/slides/images/*.png and report/slides/images/fbp_metrics.json
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio
from skimage.transform import iradon, radon

OUT = Path(__file__).resolve().parents[1] / "slides" / "images"
OUT.mkdir(parents=True, exist_ok=True)

N = 256  # image size

# Modified Shepp-Logan (Toft): intensity, semi-axes a, b, centre x0, y0, angle (deg)
SHEPP = [
    (1.0, 0.69, 0.92, 0, 0, 0),
    (-0.8, 0.6624, 0.874, 0, -0.0184, 0),
    (-0.2, 0.11, 0.31, 0.22, 0, -18),
    (-0.2, 0.16, 0.41, -0.22, 0, 18),
    (0.1, 0.21, 0.25, 0, 0.35, 0),
    (0.1, 0.046, 0.046, 0, 0.1, 0),
    (0.1, 0.046, 0.046, 0, -0.1, 0),
    (0.1, 0.046, 0.023, -0.08, -0.605, 0),
    (0.1, 0.023, 0.023, 0, -0.606, 0),
    (0.1, 0.023, 0.046, 0.06, -0.605, 0),
]

BAR_ANGLES = [0, 30, 60, 90, 120, 150]  # bar orientations in degrees


def grid():
    """Pixel-centre coordinates in [-1, 1], x to the right, y up."""
    c = (2 * np.arange(N) + 1) / N - 1
    x, y = np.meshgrid(c, -c)
    return x, y


def shepp_logan():
    x, y = grid()
    img = np.zeros((N, N))
    for amp, a, b, x0, y0, phi in SHEPP:
        c, s = np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))
        xr = (x - x0) * c + (y - y0) * s
        yr = -(x - x0) * s + (y - y0) * c
        img[(xr / a) ** 2 + (yr / b) ** 2 <= 1] += amp
    return img


def orientation_phantom():
    """Thin bars at six orientations inside a soft-tissue disk."""
    x, y = grid()
    img = np.where(x**2 + y**2 <= 0.9**2, 0.25, 0.0)
    for k, a in enumerate(BAR_ANGLES):
        pos = np.deg2rad(90 - 60 * k)  # bars placed on a ring
        cx, cy = 0.52 * np.cos(pos), 0.52 * np.sin(pos)
        c, s = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
        u = (x - cx) * c + (y - cy) * s  # along the bar
        w = -(x - cx) * s + (y - cy) * c  # across the bar
        img[(np.abs(u) <= 0.2) & (np.abs(w) <= 0.025)] = 1.0
    img[x**2 + y**2 <= 0.06**2] = 1.0  # small central dot
    return img


def arc(start, width):
    """Measured angles in degrees, 1-degree step."""
    return np.arange(start, start + width, dtype=float)


def fbp(sino_full, angles):
    """Ram-Lak FBP from the measured angles only.

    iradon normalises by the number of angles as if they covered 180 degrees,
    so rescale to keep a 1-degree weight per projection for limited arcs.
    """
    cols = angles.astype(int)
    rec = iradon(sino_full[:, cols], theta=angles, filter_name="ramp",
                 circle=False, output_size=N)
    return rec * len(angles) / 180.0


def psnr(gt, rec):
    return float(peak_signal_noise_ratio(gt, np.clip(rec, 0, 1), data_range=1.0))


def save(name, img, lo=0.0, hi=1.0):
    plt.imsave(OUT / name, np.clip(img, lo, hi), cmap="gray", vmin=lo, vmax=hi)


def save_sinogram(name, sino_full, measured):
    """Rows = angles 0..179, columns = detector bins; unmeasured rows hatched."""
    img = sino_full.T / sino_full.max()
    rows, cols = np.indices(img.shape)
    hatch = np.where((rows + cols) % 12 < 2, 0.55, 0.35)
    mask = np.zeros(180, dtype=bool)
    mask[measured.astype(int)] = True
    save(name, np.where(mask[:, None], img, hatch))


def main():
    metrics = {}
    full = arc(0, 180)

    print("Shepp-Logan ...")
    shepp = shepp_logan()
    sino = radon(shepp, theta=full, circle=False)
    save("shepp_gt.png", shepp)
    save_sinogram("shepp_sino_full.png", sino, full)
    save_sinogram("shepp_sino_90.png", sino, arc(0, 90))
    rec_full, rec_90 = fbp(sino, full), fbp(sino, arc(0, 90))
    save("shepp_fbp_full.png", rec_full)
    save("shepp_fbp_90.png", rec_90)
    metrics["shepp"] = {"fbp_full_180": psnr(shepp, rec_full),
                        "fbp_arc_0_90": psnr(shepp, rec_90)}

    print("Orientation phantom ...")
    bars = orientation_phantom()
    sino = radon(bars, theta=full, circle=False)
    save("bars_gt.png", bars)
    metrics["bars"] = {}
    runs = [
        ("bars_fbp_full.png", 0, 180),
        ("bars_fbp_arc0_w90.png", 0, 90),
        ("bars_fbp_arc45_w90.png", 45, 90),
        ("bars_fbp_arc90_w90.png", 90, 90),
        ("bars_fbp_arc60_w60.png", 60, 60),
        ("bars_fbp_arc30_w120.png", 30, 120),
    ]
    for name, start, width in runs:
        rec = fbp(sino, arc(start, width))
        save(name, rec)
        metrics["bars"][f"arc_{start}_{start + width}"] = psnr(bars, rec)

    (OUT / "fbp_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
