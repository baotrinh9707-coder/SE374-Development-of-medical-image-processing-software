import torch
from torch.nn import functional as F


def gradient(image):
    dx = F.pad(image[..., 1:] - image[..., :-1], (0, 1))
    dy = F.pad(image[..., 1:, :] - image[..., :-1, :], (0, 0, 0, 1))
    return torch.cat((dx, dy), dim=1)


def gradient_transpose(field):
    dx, dy = field[:, :1, :, :-1], field[:, 1:, :-1, :]
    return (F.pad(dx, (1, 0)) - F.pad(dx, (0, 1)) +
            F.pad(dy, (0, 0, 1, 0)) - F.pad(dy, (0, 0, 0, 1)))


@torch.no_grad()
def iterative_tv(fbp, sinogram, geometry, weight, iterations):
    """Chambolle-Pock for nonnegative box-constrained isotropic TV and L2 data fit."""
    x = fbp.clamp(0, 1)
    extrapolated = x
    p = torch.zeros_like(sinogram)
    q = torch.zeros_like(gradient(x))
    row_bound = geometry.forward(torch.ones_like(x)).flatten(1).amax(1)
    col_bound = geometry.adjoint(torch.ones_like(p)).flatten(1).amax(1)
    step = 0.99 / (8 + row_bound * col_bound).sqrt()
    dual_step = step[:, None, None]
    image_step = step[:, None, None, None]
    for _ in range(iterations):
        p = (p + dual_step * (geometry.forward(extrapolated) - sinogram)) / (1 + dual_step)
        q = q + image_step * gradient(extrapolated)
        q = q / (q.norm(dim=1, keepdim=True) / weight).clamp_min(1)
        updated = (x - image_step * (geometry.adjoint(p) + gradient_transpose(q))).clamp(0, 1)
        extrapolated = 2 * updated - x
        x = updated
    return x
