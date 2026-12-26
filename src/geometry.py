import math

import torch
from torch.nn import functional as F


def scan_angles(arcs, views):
    """Angles in radians. Each row stores start and width in clockwise degrees."""
    midpoint = (torch.arange(views, device=arcs.device, dtype=arcs.dtype) + 0.5) / views
    return torch.deg2rad(arcs[:, :1] + arcs[:, 1:] * midpoint)


def visible_wedge(arcs, height, width, *, half=True):
    """Mask of sampled angular coverage for Cartesian frequencies, modulo 180 degrees."""
    fy = torch.fft.fftfreq(height, device=arcs.device)[:, None]
    fx = torch.fft.rfftfreq(width, device=arcs.device)
    direction = torch.rad2deg(torch.atan2(fy, fx)).remainder(180)
    relative = (direction - arcs[:, 0, None, None]).remainder(180)
    mask = relative <= arcs[:, 1, None, None]
    # A Nyquist column aliases ± horizontal frequency. Keep its conjugate pairs together.
    mirrored = (-torch.arange(height, device=arcs.device)).remainder(height)
    if height % 2 == 0:
        reflected = torch.rad2deg(torch.atan2(-fy[height // 2], fx)).remainder(180)
        mask[:, height // 2] |= (reflected - arcs[:, :1]).remainder(180) <= arcs[:, 1:]
    boundary_columns = [0, width // 2] if width % 2 == 0 else [0]
    for column in boundary_columns:
        mask[:, :, column] |= mask[:, mirrored, column]
    mask[:, 0, 0] = True
    if not half:
        omitted = torch.arange((width - 1) // 2, 0, -1, device=arcs.device)
        mask = torch.cat((mask, mask[:, mirrored].index_select(-1, omitted)), dim=-1)
    return mask[:, None]


class ParallelBeam:
    """Pixel-driven linear detector interpolation and its matched transpose.

    A view angle is the detector normal in (column, row) image coordinates.
    The detector spans the image diagonal with a pitch of one pixel. Images
    have unit physical side length, so each projected pixel contributes 1/N.
    """

    def __init__(self, size, arcs, views):
        self.size = size
        self.arcs = arcs
        self.views = views
        self.detectors = 2 * math.ceil(size / math.sqrt(2)) + 1
        coordinate = torch.arange(size, dtype=arcs.dtype, device=arcs.device) - (size - 1) / 2
        yy, xx = torch.meshgrid(coordinate, coordinate, indexing="ij")
        angles = scan_angles(arcs, views)[..., None]
        positions = angles.cos() * xx.flatten() + angles.sin() * yy.flatten() + self.detectors // 2
        self.lower = positions.floor().long()
        self.upper = self.lower + 1
        self.fraction = positions - self.lower

    def forward(self, image):
        pixels = image.flatten(2).expand(-1, self.views, -1) / self.size
        sinogram = image.new_zeros(len(image), self.views, self.detectors)
        sinogram.scatter_add_(2, self.lower, pixels * (1 - self.fraction))
        sinogram.scatter_add_(2, self.upper, pixels * self.fraction)
        return sinogram

    def adjoint(self, sinogram):
        low = sinogram.gather(2, self.lower)
        high = sinogram.gather(2, self.upper)
        pixels = (low * (1 - self.fraction) + high * self.fraction).sum(dim=1) / self.size
        return pixels.reshape(-1, 1, self.size, self.size)

    def fbp(self, sinogram):
        """Zero-padded ramp filtering followed by angular quadrature."""
        padded = 1 << (2 * self.detectors - 1).bit_length()
        frequency = torch.fft.rfftfreq(padded, device=sinogram.device)
        spectrum = torch.fft.rfft(sinogram, n=padded)
        filtered = torch.fft.irfft(spectrum * frequency, n=padded)[..., :self.detectors]
        step = torch.deg2rad(self.arcs[:, 1]) / self.views
        return self.adjoint(filtered) * (step * self.size**2)[:, None, None, None]


def rotate_image(image, degrees):
    """Rotate image content clockwise around its center, with zero padding."""
    angle = torch.deg2rad(degrees)
    c, s = angle.cos(), angle.sin()
    zero = torch.zeros_like(c)
    transform = torch.stack((c, s, zero, -s, c, zero), dim=-1).reshape(-1, 2, 3)
    grid = F.affine_grid(transform, image.shape, align_corners=False)
    return F.grid_sample(image, grid, align_corners=False)


@torch.no_grad()
def check_geometry(device="cpu"):
    generator = torch.Generator(device=device).manual_seed(21)
    # A narrow arc centered at 0° measures horizontal frequency. The second arc crosses 180°.
    arcs = torch.tensor([[175., 10.], [150., 75.]], device=device)
    operator = ParallelBeam(32, arcs, 9)
    x = torch.rand(2, 1, 32, 32, generator=generator, device=device)
    y = torch.rand(2, 9, operator.detectors, generator=generator, device=device)
    lhs = (operator.forward(x) * y).sum(dim=(1, 2))
    rhs = (x * operator.adjoint(y)).flatten(1).sum(1)
    error = ((lhs - rhs).abs() / lhs.abs().clamp_min(1e-8)).max().item()
    if error >= 1e-4:
        raise AssertionError(f"Adjoint relative error {error:.3g} exceeds tolerance")
    mask = visible_wedge(arcs, 32, 32)
    if not (mask[0, 0, 0, 3] and not mask[0, 0, 3, 0]):
        raise AssertionError("Fourier mask does not match the 0° detector normal")
    full = ParallelBeam(32, arcs.new_tensor([[175., 10.]]), 1)
    bar = torch.zeros(1, 1, 32, 32, device=device)
    bar[..., :, 11:13] = 1
    data = full.forward(bar)[0, 0]
    if abs(data.argmax().item() - (full.detectors // 2 + 4)) > 1 or data.max() < 0.45:
        raise AssertionError("A vertical bar should give a narrow peak at 0° modulo 180°")
    return error
