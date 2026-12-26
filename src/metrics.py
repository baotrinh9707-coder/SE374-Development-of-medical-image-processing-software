import torch
from torch.nn import functional as F

from .datasets import ORIENTATIONS
from .geometry import visible_wedge


def psnr(prediction, reference):
    return -10 * (prediction - reference).square().flatten(1).mean(1).clamp_min(1e-12).log10()


def ssim(prediction, reference):
    coords = torch.arange(-3, 4, device=prediction.device, dtype=prediction.dtype)
    window = torch.exp(-coords.square() / (2 * 1.5**2))
    window = window / window.sum()
    kernel = torch.outer(window, window)[None, None]

    def blur(image):
        return F.conv2d(image, kernel)

    mu_x, mu_y = blur(prediction), blur(reference)
    var_x = (blur(prediction.square()) - mu_x.square()).clamp_min(0)
    var_y = (blur(reference.square()) - mu_y.square()).clamp_min(0)
    covariance = blur(prediction * reference) - mu_x * mu_y
    result = (2*mu_x*mu_y + 0.01**2) * (2*covariance + 0.03**2)
    result = result / ((mu_x.square() + mu_y.square() + 0.01**2) * (var_x + var_y + 0.03**2))
    return result.flatten(1).mean(1)


def relative_norm(error, reference):
    numerator = error.flatten(1).norm(dim=1)
    denominator = reference.flatten(1).norm(dim=1)
    return (numerator / denominator.clamp_min(1e-8)).masked_fill(denominator <= 1e-8, float("nan"))


def training_loss(prediction, reference, arcs):
    delta = prediction - reference
    height, width = delta.shape[-2:]
    missing = ~visible_wedge(arcs, height, width)
    error = torch.fft.rfft2(delta, norm="ortho").abs()
    spectral = (error * missing).sum() / missing.sum().clamp_min(1)
    return delta.abs().mean() + 0.1 * (1 - ssim(prediction, reference).mean()) + 0.1 * spectral


def edge_bins(image, threshold=0.10):
    sx = image.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
    kernels = torch.stack((sx, sx.T))[:, None]
    dx, dy = F.conv2d(F.pad(image, (1, 1, 1, 1), mode="replicate"), kernels).unbind(1)
    orientation = (torch.rad2deg(torch.atan2(dy, dx)) - 90).remainder(180)
    bins = ((orientation + 15) / 30).floor().long().remainder(6)
    active = torch.hypot(dx, dy) >= threshold
    return (bins[:, None] == torch.arange(6, device=image.device)[None, :, None, None]) & active[:, None]


def orientation_f1(prediction, reference, arcs):
    pred, target = edge_bins(prediction), edge_bins(reference)
    # Allow a one-pixel localization tolerance without allowing orientation-bin mismatches.
    near_target = F.max_pool2d(target.float(), 3, stride=1, padding=1).bool()
    near_pred = F.max_pool2d(pred.float(), 3, stride=1, padding=1).bool()
    pred_count, target_count = pred.sum(dim=(-1, -2)), target.sum(dim=(-1, -2))
    precision = (pred & near_target).sum(dim=(-1, -2)) / pred_count.clamp_min(1)
    recall = (target & near_pred).sum(dim=(-1, -2)) / target_count.clamp_min(1)
    score = 2 * precision * recall / (precision + recall).clamp_min(1e-8)
    score = score.masked_fill((pred_count + target_count) == 0, float("nan"))
    normals = (arcs.new_tensor(ORIENTATIONS) + 90).remainder(180)
    visible = (normals - arcs[:, :1]).remainder(180) <= arcs[:, 1:]
    metrics = {f"edge_f1_{angle}": score[:, index] for index, angle in enumerate(ORIENTATIONS)}
    metrics["edge_f1_visible"] = score.masked_fill(~visible, float("nan")).nanmean(dim=1)
    metrics["edge_f1_missing"] = score.masked_fill(visible, float("nan")).nanmean(dim=1)
    return metrics


def measure(prediction, target, sinogram, geometry, *, edges=False):
    reference = torch.fft.fft2(target, norm="ortho")
    error = torch.fft.fft2(prediction - target, norm="ortho")
    visible = visible_wedge(geometry.arcs, *target.shape[-2:], half=False)
    result = {
        "psnr": psnr(prediction, target),
        "ssim": ssim(prediction, target),
        "reprojection_error": relative_norm(geometry.forward(prediction) - sinogram, sinogram),
        "visible_error": relative_norm(error * visible, reference * visible),
        "missing_error": relative_norm(error * (~visible), reference * (~visible)),
    }
    if edges:
        result.update(orientation_f1(prediction, target, geometry.arcs))
    return result
