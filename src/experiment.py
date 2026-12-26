import json
import random
from itertools import product
from pathlib import Path

import numpy as np
import torch
import yaml

from .datasets import poisson_sinogram
from .geometry import ParallelBeam
from .models import make_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_STARTS = (0, 30, 60, 90, 120, 150)
TRAIN_WIDTHS = (60, 75, 105, 120)
TRAIN_ARCS = tuple(product(TRAIN_STARTS, TRAIN_WIDTHS))
TEST_ARCS = {
    "unseen_positions": tuple(product((15, 45, 75, 135), (60, 120))),
    "unseen_width_90": tuple(product(TRAIN_STARTS, (90,))),
    "narrow_width_45": tuple(product(TRAIN_STARTS, (45,))),
}


def load_config(path, *, smoke=False):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if smoke:
        config.update(size=32, views=12, train_count=16, validation_count=8,
                      test_count=8, batch_size=2, base_channels=8, epochs=1, tv_iterations=8)
    return config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # CUDA scatter accumulation can vary in the last bits. Keep CPU runs reproducible.


def select_device(name="auto"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return device


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def prepare_batch(target, arcs, config, noise_rng, noise_probability):
    geometry = ParallelBeam(config["size"], arcs, config["views"])
    with torch.no_grad():
        sinogram = geometry.forward(target)
        if noise_probability:
            noisy = poisson_sinogram(sinogram, config["photons"], noise_rng)
            use_noise = torch.rand(len(target), 1, 1, device=target.device, generator=noise_rng) < noise_probability
            sinogram = torch.where(use_noise, noisy, sinogram)
        fbp = geometry.fbp(sinogram)
    return fbp, sinogram, geometry


def write_config(run_dir, config):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "config.json"
    if path.exists() and read_config(run_dir) != config:
        raise ValueError(f"{run_dir} already belongs to another configuration. Choose a new run directory.")
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def read_config(run_dir):
    return json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))


def checkpoint_path(run_dir, variant):
    return Path(run_dir) / "checkpoints" / f"{variant}.pt"


def find_checkpoint(run_dir, variant):
    local = checkpoint_path(run_dir, variant)
    if local.is_file():
        return local
    run = Path(run_dir).resolve()
    if run.parent == PROJECT_ROOT / "runs":
        published = PROJECT_ROOT / "checkpoints" / run.name / local.name
        if published.is_file():
            return published
    return local


def load_checkpoint(run_dir, variant, device):
    payload = torch.load(find_checkpoint(run_dir, variant), map_location=device, weights_only=True)
    if payload["variant"] != variant or payload["config"] != read_config(run_dir):
        raise ValueError(f"Checkpoint metadata does not match {run_dir}: {variant}")
    model = make_model(variant, payload["config"]).to(device)
    model.load_state_dict(payload["state_dict"])
    return model.eval()
