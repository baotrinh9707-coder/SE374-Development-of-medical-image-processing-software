# Checkpoints

Published weights are in [phantom/](phantom/) and [lodopab/](lodopab/). Each file contains the model `state_dict`, its configuration, the selected epoch, and the best validation PSNR.

| File | Configuration |
| --- | --- |
| `unet_base.pt` | Residual U-Net |
| `unet_film.pt` | Residual U-Net with arc FiLM |
| `unet_rot_canon.pt` | Rotation-canonical U-Net with width conditioning and one CG stage |
| `unet_film_fourier.pt` | FiLM with Fourier-wedge gating |
| `arcf_modl_k3.pt` | Full ArcF-MoDL with three weight-shared stages |

The paired run configurations and metrics are in [runs/phantom/](../runs/phantom/) and [runs/lodopab/](../runs/lodopab/). Pass one of these run directories to the evaluation script or the demo. For LoDoPaB-CT, `scripts.eval --data-root` points to the extracted split files on the current machine.

New training runs save weights inside their own `checkpoints/` directory. To share a portable run folder, keep its `config.json` alongside that directory. The optional `training_state/` directory contains optimizer and scheduler state for resuming training.
