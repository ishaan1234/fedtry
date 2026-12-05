"""Per-dataset input channels and output regions.

BraTS / FeTS 2022: four MRI sequences in, three nested tumour regions out.
HECKTOR: CT and PET in, primary tumour (GTVp) and lymph nodes (GTVn) out.
KiTS19: CT in, kidney + tumour and tumour out.
ISLES 2022: DWI, ADC and FLAIR in, stroke lesion out.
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
    spacing_mm: float = 1.0  # isotropic voxel size of the default preprocessing


def _kits_regions(lab: torch.Tensor) -> torch.Tensor:
    # KiTS19 evaluation regions: kidney + tumour (label > 0) and tumour (label 2).
    return torch.stack([lab > 0, lab == 2], dim=1)


def _isles_regions(lab: torch.Tensor) -> torch.Tensor:
    return (lab > 0)[:, None]


DATASETS = {
    "brats": DatasetSpec("brats", ("t1", "t1ce", "t2", "flair"), ("WT", "TC", "ET"), _brats_regions),
    "hecktor": DatasetSpec("hecktor", ("ct", "pet"), ("GTVp", "GTVn"), _hecktor_regions),
    "kits": DatasetSpec("kits", ("ct",), ("Kidney", "Tumor"), _kits_regions, 1.5),
    "isles": DatasetSpec("isles", ("dwi", "adc", "flair"), ("Lesion",), _isles_regions, 1.5),
}


def get(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; known: {sorted(DATASETS)}")
    return DATASETS[name]
