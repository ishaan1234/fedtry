"""Preprocess ISLES 2022 stroke cases (DWI, ADC, FLAIR) for the trainer.

The release is BIDS, in native space, skull-stripped, with the lesion mask in DWI space:
    rawdata/sub-strokecaseXXXX/ses-0001/dwi/*_dwi.nii.gz, *_adc.nii.gz
    rawdata/sub-strokecaseXXXX/ses-0001/anat/*_FLAIR.nii.gz
    derivatives/sub-strokecaseXXXX/ses-0001/*_msk.nii.gz

Per case:
  1. Reorient to LPS. Build an isotropic --spacing grid over the brain on the DWI
     (non-zero voxels). FLAIR is resampled onto it by scanner coordinates: the
     sequences come from the same session, but no registration is applied.
  2. Resample DWI, ADC, FLAIR (linear) and the mask (nearest).
  3. Z-score each sequence inside the brain; zero outside.
  4. Save float16 image (3, D, H, W) as dwi, adc, flair and uint8 mask.

Hospitals: ISLES does not name the three stroke centres per case. The DICOM-derived
JSON sidecars give the scanner; cases are grouped into sites by scanner model and
field strength (--site_key model) or by manufacturer and field strength
(--site_key vendor). The grouping is written to partition.csv and printed.

    python scripts/prepare_isles.py --src data/isles --out data/isles_prep --workers 16
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def find_cases(src: Path):
    masks = sorted(p for p in src.rglob("*_msk.nii.gz") if not p.name.startswith("."))
    allnii = [p for p in src.rglob("*.nii.gz") if not p.name.startswith(".")]
    cases, problems = [], []
    for m in masks:
        sid = m.name.split("_")[0]                          # sub-strokecaseXXXX
        mine = [p for p in allnii if p.name.startswith(sid + "_")]
        dwi = next((p for p in mine if p.name.endswith("_dwi.nii.gz")), None)
        adc = next((p for p in mine if p.name.endswith("_adc.nii.gz")), None)
        flair = next((p for p in mine if p.name.lower().endswith("_flair.nii.gz")), None)
        if not (dwi and adc and flair):
            problems.append((sid, "missing " + ", ".join(n for n, x in (("dwi", dwi), ("adc", adc), ("flair", flair)) if x is None)))
            continue
        cases.append((sid, dwi, adc, flair, m))
    return cases, problems


def scanner(paths) -> dict:
    """Merge the JSON sidecars of a case's images."""
    meta = {}
    for p in paths:
        j = Path(str(p)[: -len(".nii.gz")] + ".json")
        if j.exists():
            try:
                meta.update({k: v for k, v in json.load(open(j)).items() if k not in meta})
            except (json.JSONDecodeError, OSError):
                pass
    return meta


def site_name(meta: dict, key: str) -> str:
    field = meta.get("MagneticFieldStrength")
    field = f"{float(field):g}T" if isinstance(field, (int, float)) or (isinstance(field, str) and field.replace('.', '', 1).isdigit()) else "nT"
    if key == "vendor":
        parts = [meta.get("Manufacturer", "unknown"), field]
    else:
        parts = [meta.get("ManufacturersModelName", meta.get("Manufacturer", "unknown")), field]
    return re.sub(r"[^A-Za-z0-9]+", "", "_".join(str(x) for x in parts).replace(" ", "")) or "unknown"


def brain_grid(img: sitk.Image, spacing: float) -> sitk.Image:
    arr = sitk.GetArrayFromImage(img)
    nz = np.argwhere(arr != 0)
    lo, hi = (nz.min(0), nz.max(0)) if len(nz) else (np.zeros(3, int), np.array(arr.shape) - 1)
    c0 = np.array(img.TransformIndexToPhysicalPoint((int(lo[2]), int(lo[1]), int(lo[0]))))
    c1 = np.array(img.TransformIndexToPhysicalPoint((int(hi[2]), int(hi[1]), int(hi[0]))))
    pmin, pmax = np.minimum(c0, c1), np.maximum(c0, c1)
    size = [int(np.ceil((b - a) / spacing)) + 1 for a, b in zip(pmin, pmax)]
    ref = sitk.Image(size, sitk.sitkFloat32)
    ref.SetSpacing((spacing,) * 3)
    ref.SetOrigin(tuple(pmin))
    ref.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
    return ref


def process(job):
    sid, dwi_p, adc_p, flair_p, msk_p, out, spacing, min_size = job
    rd = lambda p, t=sitk.sitkFloat32: sitk.DICOMOrient(sitk.ReadImage(str(p), t), "LPS")  # noqa: E731
    dwi, adc, flair, msk = rd(dwi_p), rd(adc_p), rd(flair_p), rd(msk_p, sitk.sitkUInt8)
    if dwi.GetDimension() == 4:  # rare multi-volume DWI: keep the first volume
        dwi = dwi[:, :, :, 0]
    m0 = sitk.GetArrayFromImage(msk)
    before = float((m0 > 0).sum()) * float(np.prod(msk.GetSpacing()))
    ref = brain_grid(dwi, spacing)
    res = lambda im, interp: sitk.GetArrayFromImage(  # noqa: E731
        sitk.Resample(im, ref, sitk.Transform(), interp, 0.0, im.GetPixelID()))
    chans = [res(dwi, sitk.sitkLinear), res(adc, sitk.sitkLinear), res(flair, sitk.sitkLinear)]
    seg = (res(msk, sitk.sitkNearestNeighbor) > 0).astype(np.uint8)
    after = float(seg.sum()) * spacing ** 3
    brain = chans[0] != 0
    img = np.stack([np.where(brain, (c - c[brain].mean()) / (c[brain].std() + 1e-6), 0.0) if brain.any()
                    else np.zeros_like(c) for c in chans]).astype(np.float32)
    flair_cover = float(((chans[2] != 0) & brain).sum() / max(1, brain.sum()))
    pad = [(max(0, (min_size - s + 1) // 2), max(0, (min_size - s) // 2)) for s in seg.shape]
    img = np.pad(img, [(0, 0)] + pad)
    seg = np.pad(seg, pad)
    np.save(out / f"{sid}_img.npy", img.astype(np.float16))
    np.save(out / f"{sid}_seg.npy", seg)
    return dict(case_id=sid, D=seg.shape[0], H=seg.shape[1], W=seg.shape[2],
                lesion_ratio=round(after / before, 3) if before else "",
                flair_brain_coverage=round(flair_cover, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spacing", type=float, default=1.5)
    ap.add_argument("--min_size", type=int, default=128)
    ap.add_argument("--site_key", choices=["model", "vendor"], default="model")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases, problems = find_cases(src)
    for sid, why in problems:
        print(f"  skipped {sid}: {why}")
    if not cases:
        raise SystemExit(f"no ISLES cases found under {src}")
    sites = {sid: site_name(scanner([d, ad, fl]), a.site_key) for sid, d, ad, fl, _ in cases}
    print(f"{len(cases)} cases; sites by scanner ({a.site_key}):", dict(Counter(sites.values()).most_common()))
    jobs = [(sid, d, ad, fl, m, out, a.spacing, a.min_size) for sid, d, ad, fl, m in cases]
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs), 1):
            rows.append(r)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: r["case_id"])
    (out / "meta.json").write_text(json.dumps({"spacing_mm": a.spacing}))
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "D", "H", "W"])
        w.writerows([[r["case_id"], r["D"], r["H"], r["W"]] for r in rows])
    with open(out / "partition.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Partition_ID", "Subject_ID"])
        w.writerows([[sites[r["case_id"]], r["case_id"]] for r in rows])
    with open(out / "label_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["site"])
        w.writeheader()
        w.writerows([dict(r, site=sites[r["case_id"]]) for r in rows])
    cov = [r["flair_brain_coverage"] for r in rows]
    low = [r["case_id"] for r in rows if r["flair_brain_coverage"] < 0.9]
    print(f"FLAIR covers the DWI brain: median {np.median(cov):.3f}; below 90%: {len(low)} {low[:5]}")
    lr = [r["lesion_ratio"] for r in rows if r["lesion_ratio"] != ""]
    print(f"lesion volume after / before resampling: median {np.median(lr):.3f}")
    print("done")


if __name__ == "__main__":
    main()
