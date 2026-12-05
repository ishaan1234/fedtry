"""Preprocess HECKTOR PET/CT cases into the arrays the trainer reads.

Per case:
  1. Read CT, PET and the label; reorient to LPS.
  2. Crop a head-and-neck box from the CT alone (no label used): the top of the
     body (CT > -300 HU) down --box_z mm, --box_xy mm wide, centred on the body
     in that slab. Report how much of the label falls inside, so a bad crop is visible.
  3. Resample CT (linear), PET (linear) and label (nearest) onto one grid at --spacing mm.
  4. CT: clip to [-200, 250] HU; PET: clip SUV to [0, 25]; z-score each inside the body.
     Outside the body is 0.
  5. Save float16 image (2, D, H, W) as ct, pet and uint8 labels (1 GTVp, 2 GTVn).

Also writes index.csv and partition.csv (one partition per centre, taken from the
case-ID prefix, e.g. CHUM-001 -> CHUM), and label_report.csv.

Expected layout (HECKTOR 2022 style; other layouts are found by file-name pattern):
    <src>/**/CHUM-001__CT.nii.gz, CHUM-001__PT.nii.gz, and a label CHUM-001.nii.gz
    (or CHUM-001__GT.nii.gz / CHUM-001_seg.nii.gz) anywhere under <src>.

    python scripts/prepare_hecktor.py --src data/hecktor --out data/hecktor_prep --workers 16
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

CT_SUFFIX, PET_SUFFIXES = "__CT.nii.gz", ("__PT.nii.gz", "__PET.nii.gz")
LABEL_PATTERNS = ("{cid}.nii.gz", "{cid}__GT.nii.gz", "{cid}__gt.nii.gz", "{cid}_seg.nii.gz",
                  "{cid}__seg.nii.gz", "{cid}__label.nii.gz")


def centre_of(cid: str) -> str:
    return re.split(r"[-_]", cid)[0]


def find_cases(src: Path):
    files = {p.name: p for p in src.rglob("*.nii.gz") if not p.name.startswith(".")}
    cases, problems = [], []
    for name, ct in sorted(files.items()):
        if not name.endswith(CT_SUFFIX):
            continue
        cid = name[: -len(CT_SUFFIX)]
        pet = next((files[cid + s] for s in PET_SUFFIXES if cid + s in files), None)
        lab = next((files[p.format(cid=cid)] for p in LABEL_PATTERNS if p.format(cid=cid) in files), None)
        if pet is None or lab is None:
            problems.append((cid, "no PET" if pet is None else "no label"))
            continue
        cases.append((cid, ct, pet, lab))
    return cases, problems


def _box_grid(ct: sitk.Image, spacing: float, box_xy: float, box_z: float) -> sitk.Image:
    """Reference image for the head-and-neck box, from the CT body mask only."""
    arr = sitk.GetArrayFromImage(ct)              # (z, y, x); LPS so z grows superior
    body = arr > -300
    per_slice = body.reshape(body.shape[0], -1).mean(1)
    rows = np.where(per_slice > 0.01)[0]
    k_top = int(rows.max()) if rows.size else arr.shape[0] - 1
    sz = ct.GetSpacing()                          # (x, y, z) mm
    k_low = max(0, int(round(k_top - box_z / sz[2])))
    slab = body[k_low:k_top + 1]
    ys, xs = np.nonzero(slab.any(0)) if slab.any() else (np.array([arr.shape[1] / 2]), np.array([arr.shape[2] / 2]))
    # Centre of the body in the slab, in physical coordinates.
    cy, cx = float(ys.mean()), float(xs.mean())
    top = ct.TransformContinuousIndexToPhysicalPoint((cx, cy, float(k_top)))
    n_xy, n_z = int(round(box_xy / spacing)), int(round(box_z / spacing))
    origin = (top[0] - box_xy / 2, top[1] - box_xy / 2, top[2] - box_z)
    ref = sitk.Image([n_xy, n_xy, n_z], sitk.sitkFloat32)
    ref.SetSpacing((spacing,) * 3)
    ref.SetOrigin(origin)
    ref.SetDirection((1, 0, 0, 0, 1, 0, 0, 0, 1))
    return ref


def _resample(img, ref, interp, default):
    return sitk.Resample(img, ref, sitk.Transform(), interp, default, img.GetPixelID())


def _zscore(x, mask):
    v = x[mask]
    return np.where(mask, (x - v.mean()) / (v.std() + 1e-6), 0.0) if v.size else np.zeros_like(x)


def process(job):
    cid, ct_p, pet_p, lab_p, out, spacing, box_xy, box_z, min_size = job
    img_path, seg_path = out / f"{cid}_img.npy", out / f"{cid}_seg.npy"
    ct = sitk.DICOMOrient(sitk.ReadImage(str(ct_p), sitk.sitkFloat32), "LPS")
    pet = sitk.DICOMOrient(sitk.ReadImage(str(pet_p), sitk.sitkFloat32), "LPS")
    lab = sitk.DICOMOrient(sitk.ReadImage(str(lab_p), sitk.sitkUInt8), "LPS")
    lab_arr0 = sitk.GetArrayFromImage(lab)
    vox_mm3 = float(np.prod(lab.GetSpacing()))
    before = {v: float((lab_arr0 == v).sum()) * vox_mm3 for v in (1, 2)}
    values = sorted(int(v) for v in np.unique(lab_arr0))

    ref = _box_grid(ct, spacing, box_xy, box_z)
    # Fraction of each label's original voxels whose centre lies inside the crop box.
    lo = np.array(ref.GetOrigin())
    hi = lo + np.array(ref.GetSize()) * spacing
    direction = np.array(lab.GetDirection()).reshape(3, 3)
    in_box = {}
    for v in (1, 2):
        idx = np.argwhere(lab_arr0 == v)[:, ::-1].astype(np.float64)      # (x, y, z) indices
        if len(idx) == 0:
            in_box[v] = np.nan
            continue
        phys = np.array(lab.GetOrigin()) + (idx * np.array(lab.GetSpacing())) @ direction.T
        in_box[v] = float(np.all((phys >= lo) & (phys < hi), axis=1).mean())
    ct_r = sitk.GetArrayFromImage(_resample(ct, ref, sitk.sitkLinear, -1024.0))
    pet_r = sitk.GetArrayFromImage(_resample(pet, ref, sitk.sitkLinear, 0.0))
    lab_r = sitk.GetArrayFromImage(_resample(lab, ref, sitk.sitkNearestNeighbor, 0)).astype(np.uint8)
    lab_r[lab_r > 2] = 0  # unexpected values are reported below, not trained on
    after = {v: float((lab_r == v).sum()) * spacing ** 3 for v in (1, 2)}

    body = ct_r > -300
    ct_n = _zscore(np.clip(ct_r, -200, 250), body)
    pet_n = _zscore(np.clip(pet_r, 0, 25), body)
    img = np.stack([ct_n, pet_n]).astype(np.float32)
    pad = [(max(0, (min_size - s + 1) // 2), max(0, (min_size - s) // 2)) for s in lab_r.shape]
    img = np.pad(img, [(0, 0)] + pad)
    seg = np.pad(lab_r, pad)
    np.save(img_path, img.astype(np.float16))
    np.save(seg_path, seg)
    vol_ratio = {v: (after[v] / before[v] if before[v] > 0 else np.nan) for v in (1, 2)}
    fmt = lambda x: "" if np.isnan(x) else round(x, 3)  # noqa: E731
    return dict(case_id=cid, centre=centre_of(cid), D=seg.shape[0], H=seg.shape[1], W=seg.shape[2],
                label_values=" ".join(map(str, values)),
                gtvp_ml=round(before[1] / 1000, 2), gtvn_ml=round(before[2] / 1000, 2),
                gtvp_in_box=fmt(in_box[1]), gtvn_in_box=fmt(in_box[2]),
                gtvp_volume_ratio=fmt(vol_ratio[1]), gtvn_volume_ratio=fmt(vol_ratio[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spacing", type=float, default=1.0, help="mm, isotropic")
    ap.add_argument("--box_xy", type=float, default=200.0, help="mm")
    ap.add_argument("--box_z", type=float, default=310.0, help="mm, down from the top of the body")
    ap.add_argument("--min_size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases, problems = find_cases(src)
    for cid, why in problems:
        print(f"  skipped {cid}: {why}")
    if a.limit:
        cases = cases[: a.limit]
    if not cases:
        raise SystemExit(f"no CT/PET/label triples found under {src}")
    print(f"{len(cases)} cases from {len(Counter(centre_of(c[0]) for c in cases))} centres -> {out}")
    jobs = [(cid, ct, pet, lab, out, a.spacing, a.box_xy, a.box_z, a.min_size) for cid, ct, pet, lab in cases]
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
        w.writerows([[r["centre"], r["case_id"]] for r in rows])
    with open(out / "label_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("cases per centre:", dict(sorted(Counter(r["centre"] for r in rows).items())))
    vals = Counter(v for r in rows for v in r["label_values"].split())
    print("label values seen (cases):", dict(vals))
    if set(vals) - {"0", "1", "2"}:
        print("WARNING: label values other than 0/1/2 found and set to 0; check label_report.csv")
    # The crop must keep the tumours; volume ratio only reflects resampling of small objects.
    for key in ("gtvp_in_box", "gtvn_in_box"):
        k = [r[key] for r in rows if r[key] != ""]
        bad = [r["case_id"] for r in rows if r[key] != "" and r[key] < 0.99]
        if k:
            print(f"{key}: median {np.median(k):.3f}; cases with >1% outside the crop: {len(bad)} {bad[:10]}")
        if bad:
            print("WARNING: the crop cuts off tumour in some cases; widen --box_xy / --box_z")
    for key in ("gtvp_volume_ratio", "gtvn_volume_ratio"):
        k = [r[key] for r in rows if r[key] != ""]
        if k:
            print(f"{key} after resampling: median {np.median(k):.3f}")
    print("done")


if __name__ == "__main__":
    main()
