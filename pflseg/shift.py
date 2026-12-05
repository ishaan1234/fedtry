"""Controlled, hospital-specific heterogeneity injected into otherwise shuffled data.

Two kinds, chosen to enter the network at opposite ends:

- ``intensity`` (input side): each hospital applies its own per-channel affine
  calibration to brain voxels, x -> a * x + b, with log(a) ~ N(0, s) and b ~ N(0, s)
  in z-scored units, s = strength. Background stays 0. It is applied after the
  per-volume normalization, so it is a shift that normalization does not remove.
- ``label`` (output side): each hospital annotates with its own boundary style:
  every region mask is dilated (r > 0) or eroded (r < 0) by r voxels, with r drawn
  uniformly from {-R, ..., R}, R = round(strength). Nesting of regions is preserved.

Both apply to a hospital's training, validation and test data alike: they model
what that hospital's scanner produces and how its annotators draw.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

KINDS = ("none", "intensity", "label")


def site_params(names, kind: str, strength: float, n_channels: int, seed: int = 0) -> dict:
    """Fixed per-hospital parameters, identical for every method in the grid."""
    rng = np.random.default_rng([seed, 4242])
    out = {}
    for k in names:
        if kind == "intensity":
            out[k] = (np.exp(rng.normal(0.0, strength, n_channels)), rng.normal(0.0, strength, n_channels))
        elif kind == "label":
            r = int(round(strength))
            out[k] = int(rng.integers(-r, r + 1))
        else:
            out[k] = None
    return out


def apply_intensity(x: torch.Tensor, params) -> torch.Tensor:
    """x (B, C, D, H, W); background (all channels exactly 0) is left at 0."""
    if params is None:
        return x
    a, b = params
    a = torch.as_tensor(a, dtype=x.dtype, device=x.device).view(1, -1, 1, 1, 1)
    b = torch.as_tensor(b, dtype=x.dtype, device=x.device).view(1, -1, 1, 1, 1)
    brain = (x != 0).any(dim=1, keepdim=True)
    return torch.where(brain, x * a + b, torch.zeros_like(x))


def apply_label(y: torch.Tensor, r) -> torch.Tensor:
    """y (B, R, D, H, W) region masks (bool or 0/1 float); dilate (r > 0) or erode (r < 0)."""
    if not r:
        return y
    was_bool = y.dtype == torch.bool
    z = y.float()
    k = 2 * abs(r) + 1
    if r > 0:
        z = F.max_pool3d(z, k, stride=1, padding=abs(r))
    else:
        z = 1.0 - F.max_pool3d(1.0 - z, k, stride=1, padding=abs(r))
    return z > 0.5 if was_bool else z
