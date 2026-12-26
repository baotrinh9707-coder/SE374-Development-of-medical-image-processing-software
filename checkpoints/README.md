# Checkpoints

The training script saves each configuration's best validation checkpoint under `runs/<run-name>/checkpoints/`. Every file contains the model `state_dict`, its configuration, the best validation PSNR, and the selected epoch.

| File | Configuration |
| --- | --- |
| `unet_base.pt` | Residual U-Net |
| `unet_film.pt` | Residual U-Net with arc FiLM |
| `unet_rot_canon.pt` | Rotation-canonical U-Net with width conditioning and one CG stage |
| `unet_film_fourier.pt` | FiLM with Fourier-wedge gating |
| `arcf_modl_k3.pt` | Full ArcF-MoDL with three weight-shared stages |

Keep the run's `config.json` next to the `checkpoints/` directory when sharing a run. For LoDoPaB-CT, `scripts.eval --data-root` can point to the extracted split files on another machine. `training_state/` contains optimizer and scheduler state for resuming interrupted runs. For the submission, publish `config.json` and the five best weights per full experiment. Smoke-run weights serve as an execution check.
