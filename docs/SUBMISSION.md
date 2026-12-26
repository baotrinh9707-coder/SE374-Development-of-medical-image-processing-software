# Submission Guide

## Run the full experiments

Use the `phantom` and `lodopab` profiles in the [Colab notebook](../ArcF_MoDL.ipynb). Each run trains five learned models and evaluates them on the same data as two classical baselines. Choose GPU acceleration and save the run directory to Drive. The training cell can resume at the latest completed epoch. See the [README](../README.md) for the official LoDoPaB-CT files and the CLI equivalents.

The submission includes the best weights in [checkpoints/](../checkpoints/README.md) and the corresponding configuration, metrics, and example reconstructions in `runs/<dataset>/`. Evaluation resolves the published weights automatically. A new portable run can keep its own `checkpoints/` alongside `config.json`. The following commands rerun evaluation with the published weights and regenerate the report assets.

```bash
python -m scripts.eval --run-dir runs/phantom
python -m scripts.eval --run-dir runs/lodopab --data-root data/lodopab
python -m scripts.prepare_report --run-dir runs/phantom
python -m scripts.prepare_report --run-dir runs/lodopab
```

The report and slides read generated files from `report/results/`. The export accepts the full profiles with scores for all seven methods. Inspect the reported values and error maps before adding findings to the discussion. The relative projection and spectral errors are undefined when the corresponding reference norm is zero. The means omit those cases. Reported per-slice reconstruction times include FBP initialization and exclude simulation, data loading, and metric computation.

## Rebuild and verify

- Build `report/paper/main.tex` with `latexmk -pdf main.tex` from `report/paper/`. Keep the main paper within eight pages and references within two pages. Verify the author list and corresponding email before submission.
- Build `report/slides/main.tex` from `report/slides/`. Use about 2.5 minutes for motivation, 2 for related work, 4.5 for methods and baselines, 4.5 for results and discussion, and 1.5 for the conclusion. Time a rehearsal with the demo and leave room for the 5–10 minute Q&A.
- Start the demo with `python -m streamlit run demo/app.py`. Select a full run directory, try both unseen-arc presets, and test the noise toggle. Provide the official randomized patient CSV to select test patients by ID.
- From a fresh clone, evaluate the published weights and confirm the tables match within numerical precision on comparable hardware.

## Prepare for questions

| Question | Evidence to use |
| --- | --- |
| Why condition instead of rotating the image? | Compare the canonical baseline and ArcF-MoDL on the same phantom and chest-CT slices. The canonical baseline uses one CG stage, so the comparison also includes that difference. |
| What does Fourier gating add? | Compare U-Net + FiLM with U-Net + FiLM + Fourier on the missing-wedge error and phantom edge F1. |
| What does unrolling add? | Compare U-Net + FiLM + Fourier with ArcF-MoDL. This tests three shared reconstruction stages together with CG updates. |
| Can the model introduce false structures? | Inspect the high-error examples and compare edge and spectral metrics with reprojection error. The measurements constrain only the acquired views. |
| How fast is inference? | Use `runtime_ms` from the same run and device for FBP, TV, and the learned models. A diffusion speed comparison requires a separate measurement. |
| What would a 3D scanner require? | Fan-beam and cone-beam CT require matching forward and adjoint operators and a revised treatment of frequency coverage. |
