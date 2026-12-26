from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn import functional as F


ORIENTATIONS = (0, 30, 60, 90, 120, 150)
SPLIT_OFFSETS = {"train": 0, "validation": 1_000_000, "test": 2_000_000}


class OrientationPhantom(Dataset):
    def __init__(self, size, count, seed, split):
        self.count = count
        self.seed = seed + SPLIT_OFFSETS[split]
        self.y, self.x = np.meshgrid(*[np.linspace(-1, 1, size)] * 2, indexing="ij")

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + index)
        x, y = self.x, self.y
        image = rng.uniform(0.15, 0.30) * ((x / .85)**2 + (y / .80)**2 < 1)
        # Spread the six reference bars out so that their edges remain distinct.
        for slot, orientation in enumerate(rng.permutation(ORIENTATIONS)):
            center = 2 * np.pi * slot / len(ORIENTATIONS)
            cx, cy = 0.48 * np.cos(center), 0.43 * np.sin(center)
            cx, cy = np.array([cx, cy]) + rng.uniform(-.045, .045, size=2)
            angle = np.deg2rad(orientation)
            u = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
            v = -(x - cx) * np.sin(angle) + (y - cy) * np.cos(angle)
            bar = (abs(u) < rng.uniform(.12, .22)) & (abs(v) < rng.uniform(.027, .053))
            image += rng.uniform(.22, .61) * bar
        for _ in range(3):
            cx, cy = rng.uniform(-.22, .22, size=2)
            a, b = rng.uniform(.06, .14, size=2)
            image += rng.uniform(.10, .28) * (((x - cx) / a)**2 + ((y - cy) / b)**2 < 1)
        return torch.from_numpy(np.clip(image, 0, 1).astype(np.float32))[None]


@lru_cache(maxsize=12)
def _read_chunk(path):
    with h5py.File(path, "r") as chunk:
        return np.asarray(chunk["data"], dtype=np.float32)


class LoDoPaB(Dataset):
    """Sample slices within LoDoPaB's official, patient-disjoint split files."""

    def __init__(self, root, size, count, seed, split):
        root = Path(root)
        prefix = f"ground_truth_{split}_"
        paths = sorted(root.rglob(f"{prefix}*.hdf5"))
        if not paths:
            raise FileNotFoundError(f"No {prefix}*.hdf5 under {root}. Extract the official ground-truth archives.")
        if len({path.name for path in paths}) != len(paths):
            raise ValueError(f"Duplicate official split files under {root}")
        self.size = size
        self.chunks = []
        ends = []
        for path in paths:
            with h5py.File(path, "r") as chunk:
                length = len(chunk["data"])
            self.chunks.append(str(path))
            ends.append(length + (ends[-1] if ends else 0))
        self.ends = np.asarray(ends)
        if not 0 < count <= self.ends[-1]:
            raise ValueError(f"Requested {count} {split} slices, found {self.ends[-1]} in {root}")
        rng = np.random.default_rng(seed + SPLIT_OFFSETS[split])
        self.indices = np.sort(rng.choice(self.ends[-1], size=count, replace=False))
        self.patient_ids = None
        metadata = list(root.rglob(f"patient_ids_rand_{split}.csv"))
        if len(metadata) > 1:
            raise ValueError(f"Duplicate patient ID files for {split} under {root}")
        if metadata:
            chunk_ids = np.array([int(path.stem[len(prefix):]) for path in paths])
            chunk_offsets = np.r_[0, self.ends[:-1]]
            chunks = self.ends.searchsorted(self.indices, side="right")
            official_indices = 128 * chunk_ids[chunks] + self.indices - chunk_offsets[chunks]
            patient_ids = np.loadtxt(metadata[0], dtype=int, ndmin=1, delimiter=",")
            if patient_ids.ndim != 1 or max(official_indices) >= len(patient_ids):
                raise ValueError(f"Patient ID file does not match the official {split} slice indices")
            self.patient_ids = patient_ids[official_indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        sample = self.indices[index]
        chunk = self.ends.searchsorted(sample, side="right")
        row = sample - (self.ends[chunk - 1] if chunk else 0)
        image = torch.from_numpy(_read_chunk(self.chunks[chunk])[row])[None, None]
        resized = F.interpolate(image, (self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        return resized[0].clamp(0, 1)


def make_dataset(config, split):
    args = (config["size"], config[f"{split}_count"], config["seed"], split)
    if config["dataset"] == "phantom":
        return OrientationPhantom(*args)
    if config["dataset"] == "lodopab":
        return LoDoPaB(config["data_root"], *args)
    raise ValueError(f"Unknown dataset: {config['dataset']}")


def poisson_sinogram(sinogram, photons, generator):
    """Sample transmission counts then apply a stabilized negative logarithm."""
    counts = torch.poisson(photons * (-sinogram).exp(), generator=generator)
    return -(counts.clamp_min(0.5) / photons).log()
