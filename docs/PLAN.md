# Research Plan

## Research question

How much do arc conditioning, Fourier-wedge gating, and projection consistency improve reconstruction on unseen acquisition arcs? We evaluate recovered edge orientation on synthetic phantoms and image, projection, and spectral fidelity on both phantoms and chest CT slices.

## Method

1. Reconstruct an initial image from measured projections using ramp-filtered back projection.
2. Use a residual U-Net with three encoder levels. Apply FiLM using the doubled center angle and the normalized arc width.
3. At the bottleneck, transform features with `rfft2`. Split frequencies using the visible wedge, mix channels independently in each sector, and return to image space.
4. Share the U-Net across three stages. After each residual update, use four conjugate-gradient iterations to balance measured projection fidelity with the learned update. The balance parameter starts at 0.1 and remains positive via softplus.

The Fourier mask represents angular coverage for ideal continuous parallel-beam CT. The discrete simulated views and finite detector sample that sector. Data consistency constrains the measured projections and leaves ambiguities in the missing wedge.

## Comparisons

| Method | Role |
| --- | --- |
| FBP | Analytical baseline |
| Iterative TV | Isotropic total-variation baseline solved with Chambolle–Pock |
| Rotation-Canonical U-Net + DC | Rotate the FBP image to a 90° arc center, condition on width, rotate the correction back, and run one CG stage |
| U-Net | Learned post-processing baseline |
| U-Net + FiLM | Test scan-arc conditioning |
| U-Net + FiLM + Fourier | Test Fourier-wedge gating |
| ArcF-MoDL | Test the combined model with three shared CG stages |

All learned variants use the same image L1, SSIM, and missing-wedge spectral training losses. The comparison between the final two variants measures the combined impact of adding CG and three stages.

## Evaluation

- **Train arcs:** starts at 0°, 30°, 60°, 90°, 120°, and 150°. Widths of 60°, 75°, 105°, and 120°.
- **Unseen positions:** starts at 15°, 45°, 75°, and 135° with widths of 60° or 120°.
- **Unseen width:** a 90° arc at the training positions. The optional 45° width tests extrapolation.
- **Data:** synthetic orientation phantoms and resimulated LoDoPaB-CT. LoDoPaB-CT uses its official patient-disjoint splits.
- **Measurements:** clean and Poisson-noisy inputs. Every method receives the same measurement for each case.
- **Metrics:** PSNR, SSIM, relative reprojection error, and spectral errors within and outside the visible wedge. For phantoms, report orientation-binned edge F1 with a one-pixel matching tolerance.

## Progress

- [x] Review the instructor-provided papers and related methods.
- [x] Implement the data pipeline, projection operators, seven configurations, evaluation, notebook, and demo.
- [x] Verify the smoke run, checkpoint loading, and generated evaluation outputs.
- [x] Complete full Phantom and LoDoPaB-CT runs.
- [x] Review reconstructions and failure cases. Include the full-run results in the report and slides.
- [x] Publish the best checkpoints for both datasets.
- [ ] Repeat the full evaluation from a fresh clone on comparable hardware.

See the [submission guide](SUBMISSION.md) for the full-run exports and reproduction checklist.

## Decision log

| Decision | Rationale |
| --- | --- |
| Start with 2D parallel-beam geometry | The projected directions and Fourier wedge can be aligned and checked directly. |
| Include rotation canonicalization | Test the benefit of explicit arc conditioning against a geometric normalization baseline. |
| Hold out positions and widths separately | Measure the two sources of acquisition shift independently. |
| Keep clean and noisy evaluations paired | Compare robustness on the same test slices, angles, and configurations. |
