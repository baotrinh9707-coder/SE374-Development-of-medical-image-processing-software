import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from skimage.data import shepp_logan_phantom
from skimage.transform import resize

from src.baselines import iterative_tv
from src.datasets import LoDoPaB, OrientationPhantom
from src.experiment import checkpoint_path, generator, load_checkpoint, load_config, prepare_batch, read_config, select_device
from src.geometry import scan_angles, visible_wedge
from src.metrics import measure


@st.cache_resource
def restore(run_directory, variant, device, checkpoint_version):
    return load_checkpoint(run_directory, variant, torch.device(device))


@st.cache_resource
def load_test_slices(data_root, size, count, seed):
    return LoDoPaB(data_root, size, count, seed, "test")


def display_sinogram(sinogram, arcs):
    angles = torch.rad2deg(scan_angles(arcs, sinogram.shape[1]))[0].cpu().numpy()
    projections = sinogram[0].cpu().numpy()
    # Fill display bins from the nearest sampled direction within the measured arc.
    grid = (np.arange(360) + .5) / 2
    start, width = arcs[0].cpu().numpy()
    offset = (grid - start) % 180
    unwrapped = start + offset
    nearest = np.abs(unwrapped[:, None] - angles).argmin(axis=1)
    selected = projections[nearest]
    flip = unwrapped >= 180
    selected[flip] = selected[flip, ::-1]
    image = selected.T
    missing = offset >= width
    fig, axis = plt.subplots(figsize=(4, 2.8), layout="constrained")
    axis.imshow(np.ma.array(image, mask=np.broadcast_to(missing, image.shape)),
                cmap="gray", aspect="auto", extent=(0, 180, 0, image.shape[0]))
    axis.fill_between(grid, 0, 1, where=missing, transform=axis.get_xaxis_transform(),
                      facecolor="none", edgecolor="gray", hatch="///", linewidth=0)
    axis.set(xlabel="Angle (degrees)", ylabel="Detector bin", xlim=(0, 180))
    return fig


@torch.inference_mode()
def main():
    st.set_page_config(page_title="Limited-Angle CT Reconstruction", layout="wide")
    st.title("Limited-Angle CT Reconstruction")
    st.caption("Explore simulated 2D parallel-beam acquisitions and compare reconstruction methods.")
    initial = os.environ.get("ARCF_RUN_DIR", str(ROOT / "runs" / "phantom"))
    run_dir = Path(st.sidebar.text_input("Run directory", initial)).expanduser().resolve()
    config = read_config(run_dir) if (run_dir / "config.json").is_file() else load_config(ROOT / "configs" / "phantom.yaml")
    device = select_device()
    size = config["size"]
    source = st.sidebar.selectbox("Reference image", ("Orientation Phantom", "Shepp–Logan", "LoDoPaB-CT test slice"))
    if source == "LoDoPaB-CT test slice":
        data_root = st.sidebar.text_input("LoDoPaB-CT folder", config.get("data_root", str(ROOT / "data" / "lodopab")))
        try:
            test_set = load_test_slices(data_root, size, config["test_count"], config["seed"])
        except (OSError, ValueError) as error:
            st.error(str(error))
            st.stop()
        indices = np.arange(len(test_set))
        if test_set.patient_ids is not None:
            patient = st.sidebar.selectbox("Test patient ID", np.unique(test_set.patient_ids).tolist())
            indices = indices[test_set.patient_ids == patient]
        index = st.sidebar.number_input("Test slice index", min_value=0, max_value=len(indices) - 1)
        image = test_set[int(indices[index])][None]
    elif source == "Shepp–Logan":
        image = torch.from_numpy(resize(shepp_logan_phantom(), (size, size), anti_aliasing=True).astype(np.float32))[None, None]
    else:
        index = st.sidebar.number_input("Phantom index", min_value=0, max_value=199, value=0)
        image = OrientationPhantom(size, 200, config["seed"], "test")[index][None]
    if st.sidebar.button("Preset: unseen position"):
        st.session_state.update(start=45, width=60)
    if st.sidebar.button("Preset: unseen width"):
        st.session_state.update(start=30, width=90)
    start = st.sidebar.slider("Arc start (degrees)", 0, 179, 45, key="start")
    width = st.sidebar.slider("Arc width (degrees)", 45, 150, 90, key="width")
    noise = st.sidebar.toggle("Poisson noise")
    image = image.to(device)
    arcs = torch.tensor([[float(start), float(width)]], device=device)
    fbp, sinogram, geometry = prepare_batch(image, arcs, config, generator(device, config["seed"]), float(noise))
    wedge = torch.fft.fftshift(visible_wedge(arcs, size, size, half=False)[0, 0])

    reference_col, measurement_col, wedge_col = st.columns(3)
    reference_col.image(image[0, 0].cpu().numpy(), caption="Ground truth", clamp=True)
    fig = display_sinogram(sinogram, arcs)
    measurement_col.pyplot(fig)
    plt.close(fig)
    colors = np.array([[225, 228, 234], [40, 100, 188]], dtype=np.uint8)
    wedge_col.image(colors[wedge.cpu().numpy().astype(int)], caption="Fourier coverage: blue visible, gray missing")

    predictions = {"FBP": fbp, "Iterative TV": iterative_tv(fbp, sinogram, geometry, config["tv_weight"], config["tv_iterations"])}
    for title, variant in (("U-Net", "unet_base"), ("ArcF-MoDL", "arcf_modl_k3")):
        path = checkpoint_path(run_dir, variant)
        if path.is_file():
            network = restore(str(run_dir), variant, str(device), path.stat().st_mtime_ns)
            predictions[title] = network(fbp, sinogram, geometry)
    show_error = st.checkbox("Show absolute error maps", value=True)
    rows = []
    for column, (title, prediction) in zip(st.columns(len(predictions)), predictions.items()):
        prediction = prediction.clamp(0, 1)
        column.image(prediction[0, 0].cpu().numpy(), caption=title, clamp=True)
        if show_error:
            column.image((prediction-image).abs()[0, 0].cpu().numpy(), caption=f"{title} absolute error", clamp=True)
        values = measure(prediction, image, sinogram, geometry)
        rows.append({"Method": title, "PSNR (dB)": f"{values['psnr'].item():.2f}",
                     "SSIM": f"{values['ssim'].item():.3f}", "Reprojection error": f"{values['reprojection_error'].item():.3f}",
                     "Missing-wedge error": f"{values['missing_error'].item():.3f}"})
    st.table(rows)
    if len(predictions) < 4:
        st.info("Select a run directory containing the U-Net and ArcF-MoDL checkpoints to compare all four methods.")


main()
