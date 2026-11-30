"""HECKTOR pipeline: preprocessing on mismatched PET/CT grids, then training."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")
ROOT = Path(__file__).resolve().parents[1]


def _img(arr, spacing, origin):
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing(spacing)
    im.SetOrigin(origin)
    return im


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)
    for cid in ["CHUM-001", "CHUM-002", "CHUM-003", "CHUP-001", "CHUP-002", "CHUP-003"]:
        sp, org = (2.0, 2.0, 4.0), (-128.0, -128.0, -400.0)
        z, y, x = np.mgrid[0:110, 0:128, 0:128].astype(np.float32)
        X, Y, Z = org[0] + x * sp[0], org[1] + y * sp[1], org[2] + z * sp[2]
        body = ((X ** 2 + Y ** 2 + (Z - 0) ** 2) < 80 ** 2) | ((X ** 2 + Y ** 2 < 55 ** 2) & (Z < 0) & (Z > -300))
        ct = np.where(body, 40.0, -1000.0) + rng.normal(0, 5, body.shape)
        lab = np.zeros(body.shape, np.uint8)
        lab[(X ** 2 + (Y - 20) ** 2 + (Z + 90) ** 2) < 16 ** 2] = 1
        lab[((X - 35) ** 2 + Y ** 2 + (Z + 120) ** 2) < 10 ** 2] = 2
        sitk.WriteImage(_img(ct.astype(np.float32), sp, org), str(raw / f"{cid}__CT.nii.gz"))
        sitk.WriteImage(_img(lab, sp, org), str(raw / f"{cid}.nii.gz"))
        pz, py, px = np.mgrid[0:60, 0:36, 0:36].astype(np.float32)
        po, ps = (-140.0, -140.0, -420.0), (8.0, 8.0, 8.0)
        PX, PY, PZ = po[0] + px * ps[0], po[1] + py * ps[1], po[2] + pz * ps[2]
        pet = np.zeros(pz.shape, np.float32)
        pet[(PX ** 2 + (PY - 20) ** 2 + (PZ + 90) ** 2) < 16 ** 2] = 10.0
        sitk.WriteImage(_img(pet, ps, po), str(raw / f"{cid}__PT.nii.gz"))
    out = tmp_path_factory.mktemp("prep")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/prepare_hecktor.py"), "--src", str(raw),
                        "--out", str(out), "--spacing", "4", "--min_size", "32", "--workers", "2"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "WARNING" not in r.stdout, r.stdout
    return out


def test_prepare_outputs(prepared):
    rows = list(csv.DictReader(open(prepared / "label_report.csv")))
    assert len(rows) == 6 and {r["centre"] for r in rows} == {"CHUM", "CHUP"}
    assert all(float(r["gtvp_in_box"]) == 1.0 and float(r["gtvn_in_box"]) == 1.0 for r in rows)
    img = np.load(prepared / "CHUM-001_img.npy").astype(np.float32)
    seg = np.load(prepared / "CHUM-001_seg.npy")
    assert img.shape[0] == 2 and set(np.unique(seg)) == {0, 1, 2}
    assert img[1][seg == 1].mean() > img[1][(seg == 0) & (img[0] != 0)].mean() + 1  # PET hot on tumour


def test_train_hecktor(prepared, tmp_path):
    from pflseg.train import main
    run = main(["--dataset", "hecktor", "--data_dir", str(prepared),
                "--partition", str(prepared / "partition.csv"), "--split", "in_local_1",
                "--het", "site_modality", "--rounds", "2", "--val_every", "1", "--patch", "32",
                "--batch", "2", "--workers", "0", "--out", str(tmp_path)])
    cfg = json.loads((run / "config.json").read_text())
    assert set(cfg["clients"]) == {"CHUM", "CHUP"}
    assert any(len(c["modalities"]) == 1 for c in cfg["clients"].values())
    rows = list(csv.DictReader(open(run / "test_cases.csv")))
    assert rows and {"dice_GTVp", "dice_GTVn"} <= set(rows[0])
