"""KiTS19 (permuted NIfTI axes) and ISLES 2022 (BIDS, separate FLAIR grid) pipelines."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

pytest.importorskip("SimpleITK")
ROOT = Path(__file__).resolve().parents[1]


def _run(script, *args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.fixture(scope="module")
def kits(tmp_path_factory):
    T = tmp_path_factory.mktemp("kits")
    ids = [f"case_{i:05d}" for i in range(1, 7)]
    for cid in ids:
        z, y, x = np.mgrid[0:40, 0:64, 0:64].astype(np.float32)
        body = ((x - 32) ** 2 / 28 ** 2 + (y - 32) ** 2 / 20 ** 2) < 1
        kid = ((x - 20) ** 2 + (y - 34) ** 2 + ((z - 20) * 2) ** 2) < 9 ** 2
        tum = ((x - 22) ** 2 + (y - 34) ** 2 + ((z - 20) * 2) ** 2) < 4 ** 2
        ct = np.where(body, 30.0, -1000.0)
        ct[kid], ct[tum] = 150.0, 60.0
        seg = np.zeros(ct.shape, np.uint8)
        seg[kid], seg[tum] = 1, 2
        aff = np.array([[0, 0, -1.6, 0], [0, -1.6, 0, 0], [-3.2, 0, 0, 0], [0, 0, 0, 1]], float)
        d = T / "data" / cid
        d.mkdir(parents=True)
        nib.save(nib.Nifti1Image(ct.astype(np.float32), aff), d / "imaging.nii.gz")
        nib.save(nib.Nifti1Image(seg, aff), d / "segmentation.nii.gz")
    with open(T / "part.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Partition_ID", "Subject_ID"])
        w.writerows([["kits_site0" if i < 3 else "kits_site1", c] for i, c in enumerate(ids)])
    _run("prepare_kits.py", "--src", T / "data", "--out", T / "prep", "--partition", T / "part.csv",
         "--spacing", "3", "--min_size", "32", "--workers", "2")
    return T


def test_kits_alignment_and_training(kits, tmp_path):
    img = np.load(kits / "prep/case_00001_img.npy").astype(np.float32)[0]
    seg = np.load(kits / "prep/case_00001_seg.npy")
    assert set(np.unique(seg)) == {0, 1, 2}
    assert img[seg == 1].mean() > img[seg == 2].mean() > img[(seg == 0) & (img > -1.5)].mean()
    from pflseg.train import main
    run = main(["--dataset", "kits", "--data_dir", str(kits / "prep"), "--partition", str(kits / "part.csv"),
                "--split", "out_local_1", "--rounds", "1", "--patch", "32", "--batch", "2",
                "--workers", "0", "--out", str(tmp_path)])
    assert {"dice_Kidney", "dice_Tumor"} <= set(next(csv.DictReader(open(run / "test_cases.csv"))))


@pytest.fixture(scope="module")
def isles(tmp_path_factory):
    T = tmp_path_factory.mktemp("isles")

    def grid(shape, sp, org):
        a = np.eye(4)
        a[:3, :3], a[:3, 3] = np.diag(sp), org
        P = (np.indices(shape).reshape(3, -1).T * np.array(sp) + np.array(org)).reshape(*shape, 3)
        return a, P

    for i, model in enumerate(["Achieva"] * 3 + ["Verio"] * 3, 1):
        sid = f"sub-strokecase{i:04d}"
        raw, der = T / f"rawdata/{sid}/ses-0001", T / f"derivatives/{sid}/ses-0001"
        for d in (raw / "dwi", raw / "anat", der):
            d.mkdir(parents=True)
        a, P = grid((50, 60, 24), (3.0, 3.0, 5.0), (-75.0, -90.0, -60.0))
        brain = (P[..., 0] ** 2 / 65 ** 2 + P[..., 1] ** 2 / 80 ** 2 + P[..., 2] ** 2 / 55 ** 2) < 1
        les = ((P[..., 0] - 20) ** 2 + (P[..., 1] - 10) ** 2 + P[..., 2] ** 2) < 14 ** 2
        dwi = np.where(brain, 100.0, 0.0)
        dwi[les & brain] = 300.0
        adc = np.where(brain, 800.0, 0.0)
        adc[les & brain] = 400.0
        nib.save(nib.Nifti1Image(dwi.astype(np.float32), a), raw / f"dwi/{sid}_ses-0001_dwi.nii.gz")
        nib.save(nib.Nifti1Image(adc.astype(np.float32), a), raw / f"dwi/{sid}_ses-0001_adc.nii.gz")
        nib.save(nib.Nifti1Image((les & brain).astype(np.uint8), a), der / f"{sid}_ses-0001_msk.nii.gz")
        af, Pf = grid((80, 96, 64), (2.0, 2.0, 2.0), (-80.0, -96.0, -64.0))
        bf = (Pf[..., 0] ** 2 / 65 ** 2 + Pf[..., 1] ** 2 / 80 ** 2 + Pf[..., 2] ** 2 / 55 ** 2) < 1
        lf = ((Pf[..., 0] - 20) ** 2 + (Pf[..., 1] - 10) ** 2 + Pf[..., 2] ** 2) < 14 ** 2
        fl = np.where(bf, 200.0, 0.0)
        fl[lf & bf] = 350.0
        nib.save(nib.Nifti1Image(fl.astype(np.float32), af), raw / f"anat/{sid}_ses-0001_FLAIR.nii.gz")
        json.dump({"Manufacturer": "Philips" if model == "Achieva" else "Siemens",
                   "ManufacturersModelName": model, "MagneticFieldStrength": 3},
                  open(raw / f"dwi/{sid}_ses-0001_dwi.json", "w"))
    out = _run("prepare_isles.py", "--src", T, "--out", T / "prep", "--spacing", "4",
               "--min_size", "32", "--workers", "2")
    assert "Achieva3T" in out and "Verio3T" in out
    return T


def test_isles_alignment_sites_and_training(isles, tmp_path):
    img = np.load(isles / "prep/sub-strokecase0001_img.npy").astype(np.float32)
    seg = np.load(isles / "prep/sub-strokecase0001_seg.npy")
    assert img.shape[0] == 3 and seg.sum() > 0
    dwi, adc, flair = (img[c][seg == 1].mean() for c in range(3))
    assert dwi > 1 and adc < -1 and flair > 1  # FLAIR resampled onto the DWI lesion
    parts = {r["Partition_ID"] for r in csv.DictReader(open(isles / "prep/partition.csv"))}
    assert parts == {"Achieva3T", "Verio3T"}
    from pflseg.train import main
    run = main(["--dataset", "isles", "--data_dir", str(isles / "prep"),
                "--partition", str(isles / "prep/partition.csv"), "--split", "in_local_1",
                "--het", "site_modality", "--rounds", "1", "--patch", "32", "--batch", "2",
                "--workers", "0", "--out", str(tmp_path)])
    cfg = json.loads((run / "config.json").read_text())
    assert any(len(c["modalities"]) < 3 for c in cfg["clients"].values())
