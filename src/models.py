import math

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import rotate_image, visible_wedge


class ConvBlock(nn.Module):
    def __init__(self, inputs, channels, condition_size):
        super().__init__()
        groups = math.gcd(8, channels)
        self.features = nn.Sequential(
            nn.Conv2d(inputs, channels, 3, padding=1), nn.GroupNorm(groups, channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.GroupNorm(groups, channels),
        )
        self.film = nn.Linear(condition_size, 2 * channels) if condition_size else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, image, condition):
        features = self.features(image)
        if self.film is not None:
            scale, shift = self.film(condition)[..., None, None].chunk(2, dim=1)
            features = (1 + scale) * features + shift
        return F.silu(features)


class FourierWedgeBottleneck(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Shared real-valued mixing on real and imaginary parts preserves conjugate symmetry.
        self.visible = nn.Conv2d(channels, channels, 1, bias=False)
        self.missing = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.dirac_(self.visible.weight)
        nn.init.dirac_(self.missing.weight)

    def forward(self, features, arcs):
        shape = features.shape[-2:]
        mask = visible_wedge(arcs, *shape)
        spectrum = torch.fft.rfft2(features, norm="ortho")
        measured = spectrum * mask
        missing = spectrum * (~mask)
        real = self.visible(measured.real) + self.missing(missing.real)
        imag = self.visible(measured.imag) + self.missing(missing.imag)
        return torch.fft.irfft2(torch.complex(real, imag), s=shape, norm="ortho")


class SmallUNet(nn.Module):
    def __init__(self, base_channels, condition_size=0, fourier=False):
        super().__init__()
        c = base_channels
        self.encoder = nn.ModuleList([
            ConvBlock(1, c, condition_size), ConvBlock(c, 2*c, condition_size),
            ConvBlock(2*c, 4*c, condition_size),
        ])
        self.middle = ConvBlock(4*c, 8*c, condition_size)
        self.fourier = FourierWedgeBottleneck(8*c) if fourier else None
        self.decoder = nn.ModuleList([
            ConvBlock(12*c, 4*c, condition_size), ConvBlock(6*c, 2*c, condition_size),
            ConvBlock(3*c, c, condition_size),
        ])
        self.output = nn.Conv2d(c, 1, 1)
        nn.init.normal_(self.output.weight, std=1e-3)
        nn.init.zeros_(self.output.bias)

    def forward(self, image, condition, arcs):
        features = image
        skips = []
        for block in self.encoder:
            features = block(features, condition)
            skips.append(features)
            features = F.avg_pool2d(features, 2)
        features = self.middle(features, condition)
        if self.fourier is not None:
            features = self.fourier(features, arcs)
        for block, skip in zip(self.decoder, reversed(skips)):
            features = F.interpolate(features, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            features = block(torch.cat((features, skip), dim=1), condition)
        return self.output(features)


def inner(a, b):
    return (a * b).flatten(1).sum(1)[:, None, None, None]


def cg_data_consistency(prior, rhs_data, geometry, mu, steps):
    def normal(image):
        return geometry.adjoint(geometry.forward(image)) + mu * image

    solution = prior
    residual = rhs_data + mu * prior - normal(solution)
    direction = residual
    squared = inner(residual, residual)
    for _ in range(steps):
        product = normal(direction)
        step = squared / inner(direction, product).clamp_min(1e-20)
        solution = solution + step * direction
        residual = residual - step * product
        updated = inner(residual, residual)
        direction = residual + (updated / squared.clamp_min(1e-20)) * direction
        squared = updated
    return solution


LEARNED = ("unet_base", "unet_film", "unet_rot_canon", "unet_film_fourier", "arcf_modl_k3")
LABELS = dict(zip(LEARNED, ("U-Net", "U-Net + FiLM", "Rotation-Canonical U-Net + DC",
                            "U-Net + FiLM + Fourier", "ArcF-MoDL")))


class ArcFMoDL(nn.Module):
    def __init__(self, variant, base_channels, stages, cg_steps):
        super().__init__()
        if variant not in LEARNED:
            raise ValueError(f"Unknown learned variant: {variant}")
        self.canonical = variant == "unet_rot_canon"
        self.conditioned = variant != "unet_base"
        fourier = variant in {"unet_film_fourier", "arcf_modl_k3"}
        self.network = SmallUNet(base_channels, 1 if self.canonical else 3 if self.conditioned else 0, fourier)
        self.stages = stages if variant == "arcf_modl_k3" else 1
        self.cg_steps = cg_steps if self.canonical or variant == "arcf_modl_k3" else 0
        self.raw_mu = nn.Parameter(torch.tensor(math.log(math.expm1(0.1)))) if self.cg_steps else None

    def forward(self, fbp, sinogram, geometry):
        arcs = geometry.arcs
        center = (arcs[:, 0] + arcs[:, 1] / 2).remainder(180)
        theta = 2 * torch.deg2rad(center)
        width = arcs[:, 1] / 180
        code = torch.stack((theta.cos(), theta.sin(), width), dim=1)
        rhs = geometry.adjoint(sinogram) if self.cg_steps else None
        image = fbp
        for _ in range(self.stages):
            if self.canonical:
                delta = 90 - center
                padding = math.ceil(image.shape[-1] * (math.sqrt(2) - 1) / 2)
                padded = F.pad(image, (padding,) * 4)
                canonical = rotate_image(padded, delta)
                update = self.network(canonical, width[:, None], arcs)
                update = rotate_image(update, -delta)[..., padding:-padding, padding:-padding]
            else:
                update = self.network(image, code, arcs)
            image = image + update
            if self.cg_steps:
                mu = F.softplus(self.raw_mu) + 1e-6
                image = cg_data_consistency(image, rhs, geometry, mu, self.cg_steps)
        return image


def make_model(variant, config):
    return ArcFMoDL(variant, config["base_channels"], config["stages"], config["cg_steps"])
