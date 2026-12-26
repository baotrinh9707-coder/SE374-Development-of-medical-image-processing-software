# Limited-Angle CT Reconstruction

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/baotrinh9707-coder/SE374-Development-of-medical-image-processing-software/blob/main/ArcF_MoDL.ipynb)

Course project for **SE374 — Development of Medical Image Processing Software**. ArcF-MoDL combines scan-arc conditioning, a physics-derived Fourier wedge, and weight-shared reconstruction stages for 2D parallel-beam CT.

## Run the notebook

On Colab, click **Open in Colab**, select a GPU runtime, and run the notebook cells in order. The setup cell clones this repository into the runtime. Start with `PROFILE = "smoke"`, then switch to `"phantom"` for the full synthetic experiment. Set `SAVE_TO_DRIVE = True` before training to retain the run directory across sessions. With `SKIP_EXISTING = True`, rerun the training cell to resume from the latest completed epoch.

### Local setup

Use Python 3.10–3.12. Install the pinned dependencies in the environment that runs your notebook kernel. For CUDA, install the PyTorch 2.8.0 build appropriate to your driver first.

```bash
python -m pip install -r requirements.txt
```

Open [ArcF_MoDL.ipynb](ArcF_MoDL.ipynb) in VS Code or Jupyter, then run the cells in order.

### Experiment profiles

| Profile | Data and purpose | Output directory |
| --- | --- | --- |
| `smoke` | 32×32 generated phantoms, 16 training images and one epoch per learned configuration. Checks the entire workflow on CPU or CUDA. | `runs/smoke/` |
| `phantom` | 128×128 orientation phantoms with 1,000 training, 200 validation, and 200 test images. | `runs/phantom/` |
| `lodopab` | 128×128 resampled CT slices with 2,000 training, 320 validation, and 320 test slices from the official patient-disjoint splits. | `runs/lodopab/` |

The LoDoPaB-CT profile resimulates clean and Poisson-noisy projections from the reference slices. Download and extract `ground_truth_train.zip`, `ground_truth_validation.zip`, and `ground_truth_test.zip` under `data/lodopab/` or set the data path in the notebook. Keep original split filenames. The optional `patient_ids_rand_*.csv` files enable patient selection in the demo. [Official LoDoPaB-CT data archive](https://zenodo.org/records/3384092)

## Run from the command line

From the repository root:

```bash
python -m scripts.train --config configs/phantom.yaml --smoke --run-dir runs/smoke --skip-existing
python -m scripts.eval --run-dir runs/smoke
python -m scripts.make_report_figs --run-dir runs/smoke
python -m streamlit run demo/app.py
```

Run `python -m unittest discover -s tests -v` to verify the projector and Fourier geometry, official patient indexing, and training resumption.

Select the desired run directory in the demo sidebar. Without checkpoints, the demo can compare FBP and iterative TV. To run the full study, omit `--smoke`, choose the appropriate YAML config, and give each experiment a dedicated run directory. Set `--narrow` on evaluation to include the optional 45° test. CUDA runs can differ in the last digits due to scatter accumulation.

Each run writes a configuration, training histories, the best weights for each learned method, individual and mean test scores, LaTeX tables, and figures. Use smoke outputs to check execution. For exporting full-run results and preparing the hand-in, see the [submission guide](docs/SUBMISSION.md).

## Reproduce the published results

The five weights per dataset are in [checkpoints/](checkpoints/README.md). Evaluation and the demo find them automatically when you select `runs/phantom` or `runs/lodopab` from this checkout. Use the original test data and a comparable runtime when comparing metrics.

```bash
python -m scripts.eval --run-dir runs/phantom
python -m scripts.eval --run-dir runs/lodopab --data-root data/lodopab
```

## Repository layout

```text
SE374-Development-of-medical-image-processing-software/
├── README.md
├── requirements.txt
├── ArcF_MoDL.ipynb
├── configs/
│   ├── phantom.yaml
│   └── lodopab.yaml
├── src/
│   ├── geometry.py
│   ├── datasets.py
│   ├── baselines.py
│   ├── models.py
│   └── metrics.py
├── scripts/
│   ├── train.py
│   ├── eval.py
│   ├── make_report_figs.py
│   └── prepare_report.py
├── checkpoints/
│   ├── README.md
│   ├── phantom/               # Five trained Phantom checkpoints
│   └── lodopab/               # Five trained LoDoPaB-CT checkpoints
├── demo/
│   └── app.py
├── docs/
│   ├── PLAN.md
│   └── SUBMISSION.md
├── papers/
│   └── README.md
├── runs/                      # Configurations, scores, figures, and examples
├── tests/
└── report/
    ├── paper/                 # Springer one-column LaTeX and PDF
    ├── slides/                # Beamer LaTeX and PDF for the 15-minute talk
    └── results/               # Tables and figures used by both documents
```

[Springer report (PDF)](report/paper/main.pdf) · [Presentation (PDF)](report/slides/main.pdf) · [Research plan](docs/PLAN.md) · [Reading list](papers/README.md)
