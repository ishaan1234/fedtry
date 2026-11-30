"""Per-dataset input channels and output regions.

BraTS / FeTS 2022: four MRI sequences in, three nested tumour regions out.
HECKTOR: CT and PET in, primary tumour (GTVp) and lymph nodes (GTVn) out.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


def _brats_regions(lab: torch.Tensor) -> torch.Tensor:
    # WT = any tumour; TC = necrosis + enhancing; ET = enhancing (label 4, or 3).
    wt = lab > 0
    et = (lab == 4) | (lab == 3)
    tc = (lab == 1) | et
    return torch.stack([wt, tc, et], dim=1)


def _hecktor_regions(lab: torch.Tensor) -> torch.Tensor:
    return torch.stack([lab == 1, lab == 2], dim=1)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    channels: tuple[str, ...]
    regions: tuple[str, ...]
    to_regions: Callable[[torch.Tensor], torch.Tensor]  # (B, D, H, W) labels -> (B, R, D, H, W) bool


DATASETS = {
    "brats": DatasetSpec("brats", ("t1", "t1ce", "t2", "flair"), ("WT", "TC", "ET"), _brats_regions),
    "hecktor": DatasetSpec("hecktor", ("ct", "pet"), ("GTVp", "GTVn"), _hecktor_regions),
}


def get(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")
    return DATASETS[name]
