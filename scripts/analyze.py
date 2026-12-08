"""Collect finished runs into the study's results tables.

Per dataset, network (column ``model``: dynunet unless a run used --arch, --norm
or --fusion) and heterogeneity setting:

- Seeds are averaged per test case first, so a case counts once in every test,
  however many seeds a method was run with (the "Seeds" column says how many).
- Methods covering every (case, fold) of the setting form the main table and are
  compared on exactly the same cases. Methods run on only part of the folds
  (exploratory) are listed separately, each against the reference on its own subset.
- p is a paired two-sided Wilcoxon test on per-case mean Dice against the reference
  (fedavg+ft if present, else fedavg), Holm-corrected within each setting.
- HD95 is in mm. Runs written before HD95 was scaled by the voxel size
  (no ``hd95_units`` column) are converted here; the 373.13 mm empty-prediction
  penalty is left as is.

    python scripts/analyze.py --runs results/runs --out results/final/brats_both_seeds --dataset brats
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pflseg.datasets import DATASETS  # noqa: E402
from pflseg.evaluate import HD95_EMPTY_PRED  # noqa: E402

KEY = ["case", "fold"]


def holm(p: dict[str, float]) -> dict[str, float]:
    items = sorted((v, k) for k, v in p.items() if not np.isnan(v))
    out, running, m = {k: np.nan for k in p}, 0.0, len(items)
    for i, (v, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * v))
        out[k] = running
    return out


def load(runs: str) -> pd.DataFrame:
    frames = []
    for s in glob.glob(f"{runs}/*/summary.json"):
        d = Path(s).parent
        if (d / "test_cases.csv").exists():
            frames.append(pd.read_csv(d / "test_cases.csv"))
    if not frames:
        raise SystemExit(f"no finished runs under {runs}/")
    df = pd.concat(frames, ignore_index=True)
    df["dataset"] = df["dataset"].fillna("brats") if "dataset" in df else "brats"
    df["tag"] = df["tag"].fillna("").astype(str) if "tag" in df else ""
    df["model"] = df["model"].fillna("dynunet") if "model" in df else "dynunet"
    if "hd95_units" not in df:
        df["hd95_units"] = np.nan
    df["hd95_units"] = df["hd95_units"].astype(object)
    return df


def hd95_to_mm(df: pd.DataFrame) -> pd.DataFrame:
    """Older runs stored HD95 in voxels; scale them by the dataset's voxel size."""
    old = df["hd95_units"].isna()
    for ds, spec in DATASETS.items():
        rows = old & (df.dataset == ds)
        if spec.spacing_mm == 1.0 or not rows.any():
            continue
        for c in [c for c in df.columns if c.startswith("hd95_") and c != "hd95_units"]:
            v = df.loc[rows, c]
            df.loc[rows, c] = np.where(np.isclose(v, HD95_EMPTY_PRED), v, v * spec.spacing_mm)
    df.loc[old, "hd95_units"] = "mm (converted)"
    return df


def seed_average(df: pd.DataFrame, regions) -> pd.DataFrame:
    """One row per (dataset, het, method, case, fold): metrics averaged over seeds."""
    keys = ["dataset", "model", "het", "method", "case", "fold", "site"]
    cols = ["dice_mean"] + [f"dice_{r}" for r in regions] + [f"hd95_{r}" for r in regions]
    agg = {c: "mean" for c in cols}
    agg.update(n_train_site=("n_train_site", "first"), modalities=("modalities", "first"),
               n_seeds=("seed", "nunique"))
    agg = {k: (v if isinstance(v, tuple) else (k, v)) for k, v in agg.items()}
    return df.groupby(keys, dropna=False).agg(**agg).reset_index()


def p_fmt(p):
    return "" if np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--dataset", default="", help="brats, hecktor, kits or isles; default: all")
    ap.add_argument("--tag", default="", help="only runs with this --tag (e.g. fg for KiTS)")
    a = ap.parse_args()
    df = load(a.runs)
    df = df[df.tag == a.tag]
    if "modality_seed" in df:   # other missing-sequence assignments (modassign.txt) are analysed separately
        ms = pd.to_numeric(df.modality_seed, errors="coerce")
        df = df[ms.isna() | (ms == 0)]
    if a.dataset:
        df = df[df.dataset == a.dataset]
    if df.empty:
        raise SystemExit(f"no runs for dataset {a.dataset!r} with tag {a.tag!r}")
    df = hd95_to_mm(df.copy())
    REG = [c[5:] for c in df.columns if c.startswith("dice_") and c != "dice_mean" and df[c].notna().any()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all_cases.csv", index=False)          # every prediction, per seed
    cases = seed_average(df, REG)
    cases["tag"] = a.tag
    cases.to_csv(out / "cases_seed_averaged.csv", index=False)

    site = (cases.groupby(["dataset", "model", "het", "method", "site"])
                 .agg(n_test=("case", "size"), n_train=("n_train_site", "first"),
                      modalities=("modalities", "first"), dice=("dice_mean", "mean"))
                 .reset_index())
    site.to_csv(out / "per_site.csv", index=False)

    lines = ["# Results", "",
             f"{len(df)} test predictions from {df.groupby(['dataset', 'het', 'method', 'fold', 'seed']).ngroups} runs. "
             f"Dice is the mean over {', '.join(REG)} unless named; HD95 is in mm. Seeds are averaged per case "
             "before any test. p: paired two-sided Wilcoxon on per-case Dice against the reference, Holm-corrected "
             "within each setting.", ""]
    best_rows = []
    for (dset, model, het), g in cases.groupby(["dataset", "model", "het"]):
        methods = sorted(g.method.unique())
        ref = "fedavg+ft" if "fedavg+ft" in methods else ("fedavg" if "fedavg" in methods else methods[0])
        universe = set(map(tuple, g[KEY].drop_duplicates().to_numpy()))
        cover = {m: set(map(tuple, g[g.method == m][KEY].to_numpy())) for m in methods}
        complete = [m for m in methods if cover[m] == universe]
        partial = [m for m in methods if m not in complete]
        r = g[g.method == ref].set_index(KEY)
        S = site[(site.dataset == dset) & (site.model == model) & (site.het == het)]
        rs = S[S.method == ref].set_index("site")["dice"]

        def row(m):
            x = g[g.method == m]
            xs = S[S.method == m].set_index("site")["dice"]
            pr = x.set_index(KEY)[["dice_mean"]].join(r[["dice_mean"]], rsuffix="_ref", how="inner")
            diff = pr.dice_mean - pr.dice_mean_ref
            p = (float(wilcoxon(pr.dice_mean, pr.dice_mean_ref).pvalue)
                 if m != ref and len(pr) >= 6 and np.any(diff != 0) else np.nan)
            common = xs.index.intersection(rs.index)
            return dict(method=m, cases=len(x), seeds=int(x.n_seeds.max()), dice=x.dice_mean.mean(),
                        ref_dice_same_cases=pr.dice_mean_ref.mean(),
                        **{f"dice_{k}": x[f"dice_{k}"].mean() for k in REG},
                        hd95=np.nanmean(x[[f"hd95_{k}" for k in REG]].to_numpy()),
                        site_mean=xs.mean(), worst_site=xs.min(), delta=diff.mean(), p=p,
                        better=int((xs[common] > rs[common]).sum()),
                        worse=int((xs[common] < rs[common]).sum()), n_sites=len(common))

        t = pd.DataFrame([row(m) for m in complete])
        adj = holm(dict(zip(t.method, t.p)))
        t["p_holm"] = t.method.map(adj)
        t = t.sort_values("dice", ascending=False)
        prefix = ("" if dset == "brats" else f"{dset}_") + ("" if model == "dynunet" else f"{model}_")
        t.to_csv(out / f"table_{prefix}{het}.csv", index=False)
        label = f"{dset} / {het}" if model == "dynunet" else f"{dset} / {model} / {het}"
        best_rows.append(dict(het=label, best=t.iloc[0].method, dice=t.iloc[0].dice, ref=ref))

        lines += [f"## {label}", "",
                  f"Reference: `{ref}`. All methods below cover the same {len(universe)} test cases.", "",
                  "| Method | Seeds | Dice | " + " | ".join(REG) + " | HD95 (mm) | Site mean | Worst site "
                  "| Δ vs ref | Sites better / worse | p (Holm) |",
                  "| --- | --: | --: |" + " --: |" * len(REG) + " --: | --: | --: | --: | --: | --: |"]
        for _, x in t.iterrows():
            dl = "" if x.method == ref else f"{x.delta:+.4f}"
            bw = "" if x.method == ref else f"{x.better} / {x.worse} of {x.n_sites}"
            regs = " | ".join(f"{x[f'dice_{k}']:.4f}" for k in REG)
            lines.append(f"| `{x.method}` | {x.seeds} | {x.dice:.4f} | {regs} | {x.hd95:.2f} | {x.site_mean:.4f} "
                         f"| {x.worst_site:.4f} | {dl} | {bw} | {p_fmt(x.p_holm)} |")
        if partial:
            pt = pd.DataFrame([row(m) for m in partial])
            pt["p_holm"] = pt.method.map(holm(dict(zip(pt.method, pt.p))))
            lines += ["", "Exploratory methods run on part of the folds only; each compared with the reference "
                          "on its own cases (not rankable against the table above):", "",
                      "| Method | Cases | Seeds | Dice | Reference on same cases | Δ vs ref | p (Holm) |",
                      "| --- | --: | --: | --: | --: | --: | --: |"]
            for _, x in pt.iterrows():
                lines.append(f"| `{x.method}` | {x.cases} | {x.seeds} | {x.dice:.4f} | {x.ref_dice_same_cases:.4f} "
                             f"| {x.delta:+.4f} | {p_fmt(x.p_holm)} |")
        lines.append("")

    lines += ["## Best method per setting (complete methods only)", "", "| Setting | Best | Dice | Reference |",
              "| --- | --- | --: | --- |"]
    lines += [f"| {b['het']} | `{b['best']}` | {b['dice']:.4f} | `{b['ref']}` |" for b in best_rows]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}/summary.md, table_*.csv, per_site.csv, all_cases.csv, cases_seed_averaged.csv")


if __name__ == "__main__":
    main()
