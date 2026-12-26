import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

import scripts.train as training
from src.datasets import LoDoPaB
from src.experiment import checkpoint_path, find_checkpoint, load_config, select_device
from src.geometry import check_geometry, visible_wedge
from src.metrics import relative_norm


ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_projection_and_fourier_geometry(self):
        self.assertLess(check_geometry("cpu"), 1e-4)
        arcs = torch.tensor([[175., 45.], [75., 60.]])
        for height, width in ((16, 16), (15, 16), (16, 15), (15, 15)):
            mask = visible_wedge(arcs, height, width, half=False)
            iy = (-torch.arange(height)).remainder(height)
            ix = (-torch.arange(width)).remainder(width)
            self.assertTrue(torch.equal(mask, mask[:, :, iy][:, :, :, ix]))
            self.assertTrue(torch.equal(mask[..., :width//2+1], visible_wedge(arcs, height, width)))
        self.assertTrue(torch.isnan(relative_norm(torch.ones(1, 2), torch.zeros(1, 2))).all())

    def test_lodopab_patient_lookup_uses_official_chunk_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with h5py.File(root / "ground_truth_test_001.hdf5", "w") as chunk:
                chunk["data"] = np.zeros((2, 16, 16), dtype=np.float32)
            ids = np.r_[np.full(128, 692), 693, 694]
            np.savetxt(root / "patient_ids_rand_test.csv", ids, fmt="%d")
            dataset = LoDoPaB(root, 16, 2, 374, "test")
            self.assertEqual(dataset.patient_ids.tolist(), [693, 694])
            self.assertEqual(tuple(dataset[0].shape), (1, 16, 16))

    def test_epoch_resume_matches_uninterrupted_training(self):
        select_device("cpu")
        config = load_config(ROOT / "configs/phantom.yaml", smoke=True)
        config.update(epochs=2, train_count=4, validation_count=2)
        variant = "arcf_modl_k3"
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            full, interrupted = Path(directory) / "full", Path(directory) / "interrupted"
            training.train(config, full, (variant,), "cpu")
            with patch.object(training, "save_history", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    training.train(config, interrupted, (variant,), "cpu")
            training.train(config, interrupted, (variant,), "cpu", skip_existing=True)
            names = (full / "training_state" / f"{variant}.pt", interrupted / "training_state" / f"{variant}.pt")
            expected, actual = (torch.load(path, map_location="cpu", weights_only=True) for path in names)
            self.assertEqual(expected["history"], actual["history"])
            for name, parameter in expected["model"].items():
                self.assertTrue(torch.equal(parameter, actual["model"][name]), name)
            self.assertTrue((interrupted / "checkpoints" / f"{variant}.pt").is_file())

    def test_published_checkpoints_and_local_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / "runs" / "phantom"
            local = checkpoint_path(run, "arcf_modl_k3")
            published = root / "checkpoints" / "phantom" / local.name
            published.parent.mkdir(parents=True)
            published.touch()
            with patch("src.experiment.PROJECT_ROOT", root):
                self.assertEqual(find_checkpoint(run, "arcf_modl_k3"), published)
                local.parent.mkdir(parents=True)
                local.touch()
                self.assertEqual(find_checkpoint(run, "arcf_modl_k3"), local)
                custom = root / "custom" / "phantom"
                self.assertEqual(find_checkpoint(custom, "arcf_modl_k3"), checkpoint_path(custom, "arcf_modl_k3"))


if __name__ == "__main__":
    unittest.main()
