"""Preprocess KiTS19 kidney CT cases (the Fed-KiTS2019 subset) for the trainer.

Per case:
  1. Read imaging.nii.gz and segmentation.nii.gz; reorient to LPS.
  2. Crop to the body (CT > -500 HU), found from the CT alone, and resample CT (linear)
     and labels (nearest) to an isotropic --spacing grid.
  3. CT: clip to [-79, 304] HU and scale with fixed foreground statistics
     (mean 101, sd 76.9), as nnU-Net does for KiTS19.
  4. Save float16 image (1, D, H, W) and uint8 labels (0 background, 1 kidney, 2 tumour).

Only cases listed in --partition are processed (default: the 96-case FLamby split).

    python scripts/prepare_kits.py --src data/kits19/data --out data/kits19_prep --workers 16
"""
from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import SimpleITK as sitk

CLIP, MEAN, SD = (-79.0, 304.0), 101.0, 76.9


def body_grid(ct: sitk.Image, spacing: float, threshold: float = -500.0) -> sitk.Image:
    arr = sitk.GetArrayFromImage(ct)                       # (z, y, x)
    body = arr > threshold
    lo, hi = [], []
    for ax in range(3):
        other = tuple(i for i in range(3) if i != ax)
        frac = body.mean(axis=other)
        idx = np.where(frac > 0.01)[0]
        lo.append(int(idx.min()) if idx.size else 0)
        hi.append(int(idx.max()) if idx.size else arr.shape[ax] - 1)
    # (z, y, x) index box -> physical corners via (x, y, z) indices
    c0 = np.array(ct.TransformIndexToPhysicalPoint((lo[2], lo[1], lo[0])))
    c1 = np.array(ct.TransformIndexToPhysicalPoint((hi[2], hi[1], hi[0])))
    pmin, pmax = np.minimum(c0, c1), np.maximum(c0, c1)
    size = [int(np.ceil((b - a) / spacing)) + 1 for a, b in zip(pmin, pmax)]
    ref = sitk.Image(size, sitk.sitkFloat32)
    ref.SetSpacing((spacing,) * 3)
    ref.SetOrigin(tuple(pmin))
    ref.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
    return ref


def process(job):
    cid, img_p, seg_p, out, spacing, min_size = job
    ct = sitk.DICOMOrient(sitk.ReadImage(str(img_p), sitk.sitkFloat32), "LPS")
    lab = sitk.DICOMOrient(sitk.ReadImage(str(seg_p), sitk.sitkUInt8), "LPS")
    lab0 = sitk.GetArrayFromImage(lab)
    vox0 = float(np.prod(lab.GetSpacing()))
    before = {v: float((lab0 == v).sum()) * vox0 for v in (1, 2)}
    ref = body_grid(ct, spacing)
    ct_r = sitk.GetArrayFromImage(sitk.Resample(ct, ref, sitk.Transform(), sitk.sitkLinear, -1024.0))
    lab_r = sitk.GetArrayFromImage(sitk.Resample(lab, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0))
    after = {v: float((lab_r == v).sum()) * spacing ** 3 for v in (1, 2)}
    img = ((np.clip(ct_r, *CLIP) - MEAN) / SD)[None].astype(np.float32)
    air = (CLIP[0] - MEAN) / SD
    pad = [(max(0, (min_size - s + 1) // 2), max(0, (min_size - s) // 2)) for s in lab_r.shape]
    img = np.pad(img, [(0, 0)] + pad, constant_values=air)
    seg = np.pad(lab_r.astype(np.uint8), pad)
    np.save(out / f"{cid}_img.npy", img.astype(np.float16))
    np.save(out / f"{cid}_seg.npy", seg)
    ratio = {v: (after[v] / before[v] if before[v] else float("nan")) for v in (1, 2)}
    return dict(case_id=cid, D=seg.shape[0], H=seg.shape[1], W=seg.shape[2],
                kidney_ratio=round(ratio[1], 3), tumour_ratio=round(ratio[2], 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with case_XXXXX/imaging.nii.gz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--partition", default="partitions/kits19/partition.csv")
    ap.add_argument("--spacing", type=float, default=1.5)
    ap.add_argument("--min_size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wanted = [r["Subject_ID"] for r in csv.DictReader(open(a.partition))]
    jobs, missing = [], []
    for cid in wanted:
        hits = list(src.rglob(f"{cid}/imaging.nii.gz"))
        seg = hits[0].parent / "segmentation.nii.gz" if hits else None
        if not hits or not seg.exists():
            missing.append(cid)
            continue
        jobs.append((cid, hits[0], seg, out, a.spacing, a.min_size))
    print(f"{len(jobs)} of {len(wanted)} partition cases found under {src}")
    if missing:
        print(f"WARNING: missing {len(missing)} cases, e.g. {missing[:5]}")
    if not jobs:
        raise SystemExit("nothing to do")
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs), 1):
            rows.append(r)
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: r["case_id"])
    (out / "meta.json").write_text(json.dumps({"spacing_mm": a.spacing}))
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "D", "H", "W"])
        w.writerows([[r["case_id"], r["D"], r["H"], r["W"]] for r in rows])
    with open(out / "label_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in ("kidney_ratio", "tumour_ratio"):
        v = [r[k] for r in rows if not np.isnan(r[k])]
        low = [r["case_id"] for r in rows if not np.isnan(r[k]) and r[k] < 0.9]
        print(f"{k} (label volume after / before): median {np.median(v):.3f}; below 0.9: {len(low)} {low[:5]}")
    print("done")


if __name__ == "__main__":
    main()
