"""Does the answer depend on the network? Fusion point, architecture, normalization.

For every network that has runs (column ``model``: dynunet = the study's DynUNet
with instance norm and early fusion; dynunet-late = one encoder per sequence;
dynunet-bn and segresnet-bn = batch norm, where norm_local is FedBN;
segresnet = SegResNet with instance norm) and every setting:

- contrasts within the network, paired per test case (seed 0 for every network,
  so the main grid's second seed does not tilt the comparison), with the number of
  hospitals where the first method is better;
- the same contrast compared between networks within case (e.g. how much the
  head-minus-stem gap changes from early to late fusion);
- how a contrast changes from all sequences (site) to sequences missing
  (site_modality) within the same network, within case.

    python scripts/controls.py --runs results/runs --out results/final/controls.md
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

CONTRASTS = [("out_local_1", "in_local_1", "head − stem"),
             ("norm_local", "fedavg", "norm − FedAvg"),
             ("norm_local", "fedavg+ft", "norm − FedAvg+ft"),
             ("out_local_1", "fedavg+ft", "head − FedAvg+ft"),
             ("in_local_1", "fedavg+ft", "stem − FedAvg+ft"),
             ("fusion_local", "fedavg+ft", "fusion − FedAvg+ft"),
             ("fusion_local", "in_local_1", "fusion − stem")]
KEY = ["case", "fold"]


def load(runs):
    fr = [pd.read_csv(Path(p).parent / "test_cases.csv") for p in glob.glob(f"{runs}/*/summary.json")
          if (Path(p).parent / "test_cases.csv").exists()]
    df = pd.concat(fr, ignore_index=True)
    for c, v in (("dataset", "brats"), ("tag", ""), ("model", "dynunet"), ("shift", "none"), ("client_cap", 0)):
        df[c] = df[c].fillna(v) if c in df else v
    df["tag"] = df["tag"].astype(str).replace("nan", "")
    df = df[(df.tag == "") & (df["shift"] == "none") & (df.client_cap == 0) & (df.seed == 0)]
    if "modality_seed" in df:
        df = df[df.modality_seed.fillna(0) == 0]
    return df


def p_fmt(p):
    return "" if p is None or np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def diff(df, a, b):
    """Per-case Dice(a) - Dice(b), with the case's hospital."""
    x = df[df.method == a].set_index(KEY)
    y = df[df.method == b].set_index(KEY)
    j = x[["dice_mean", "site"]].join(y[["dice_mean"]], rsuffix="_b", how="inner")
    return (j.dice_mean - j.dice_mean_b).rename("d").to_frame().assign(site=j.site)


def test(d):
    if len(d) < 6 or not (d.d != 0).any():
        return np.nan
    return wilcoxon(d.d).pvalue


def cell(d):
    if d.empty:
        return ""
    h = d.groupby("site").d.mean()
    return f"{d.d.mean():+.4f} ({p_fmt(test(d))}; {int((h > 0).sum())}/{len(h)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results/final/controls.md")
    a = ap.parse_args()
    df = load(a.runs)
    L = ["# Network controls: fusion point, architecture, normalization", "",
         "Cells: mean per-case Dice difference (paired Wilcoxon p; hospitals where the first method is better / "
         "hospitals). Seed 0 for every network. Only cases that both methods were tested on.", ""]
    for ds in sorted(df.dataset.unique()):
        d0 = df[df.dataset == ds]
        models = [m for m in ("dynunet", "dynunet-late", "dynunet-bn", "segresnet", "segresnet-bn",
                              "dynunet-bn-late") if (d0.model == m).any()]
        if models == ["dynunet"]:
            continue
        for het in ("site", "modality", "site_modality"):
            d1 = d0[d0.het == het]
            ms = [m for m in models if (d1.model == m).any()]
            if len(ms) < 2:
                continue
            L += [f"## {ds} / {het}", "", "| Network | FedAvg+ft Dice | " + " | ".join(c[2] for c in CONTRASTS) + " |",
                  "| --- | --: |" + " --- |" * len(CONTRASTS)]
            for m in ms:
                x = d1[d1.model == m]
                ref = x[x.method == "fedavg+ft"].dice_mean
                L.append(f"| {m} | {ref.mean():.4f} | " if len(ref) else f"| {m} | |")
                L[-1] += " | ".join(cell(diff(x, a_, b_)) for a_, b_, _ in CONTRASTS) + " |"
            L += ["", "Change of each contrast against the study network (same cases, within case):", "",
                  "| Network | " + " | ".join(c[2] for c in CONTRASTS) + " |", "| --- |" + " --- |" * len(CONTRASTS)]
            base = d1[d1.model == "dynunet"]
            for m in ms[1:]:
                x = d1[d1.model == m]
                cells = []
                for a_, b_, _ in CONTRASTS:
                    u, v = diff(x, a_, b_), diff(base, a_, b_)
                    j = u.join(v[["d"]], rsuffix="_0", how="inner")
                    cells.append(cell(pd.DataFrame({"d": j.d - j.d_0, "site": j.site})) if len(j) else "")
                L.append(f"| {m} − dynunet | " + " | ".join(cells) + " |")
            L.append("")
        # setting effect within each network
        rows = []
        for m in models:
            x = d0[d0.model == m]
            s, sm = x[x.het == "site"], x[x.het == "site_modality"]
            if s.empty or sm.empty:
                continue
            cells = []
            for a_, b_, _ in CONTRASTS:
                u, v = diff(sm, a_, b_), diff(s, a_, b_)
                j = u.join(v[["d"]], rsuffix="_0", how="inner")
                cells.append(cell(pd.DataFrame({"d": j.d - j.d_0, "site": j.site})) if len(j) else "")
            rows.append(f"| {m} | " + " | ".join(cells) + " |")
        if rows:
            L += [f"## {ds}: change from all sequences (site) to sequences missing (site_modality)", "",
                  "Same hospitals and cases in both settings; within-case change of each contrast.", "",
                  "| Network | " + " | ".join(c[2] for c in CONTRASTS) + " |", "| --- |" + " --- |" * len(CONTRASTS)]
            L += rows + [""]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
