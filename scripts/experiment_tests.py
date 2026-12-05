"""Analysis of the two controlled experiments.

shift: hospitals shuffled (all sequences), then one injected difference per run
  (experiments/shift.txt, tag shiftexp). Prediction: the head-minus-stem gap rises
  under label (output-side) shift and falls under intensity (input-side) shift.
cap: the two large hospitals capped to 5-80 training cases, the rest of the
  federation unchanged (experiments/cap.txt, tag capexp); the uncapped point comes
  from the main grid (untagged, same folds and seed).

    python scripts/experiment_tests.py --runs results/runs --out results/final/experiments
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

BIG = ("site01", "site18")


def load(runs):
    fr = [pd.read_csv(Path(p).parent / "test_cases.csv") for p in glob.glob(f"{runs}/*/summary.json")
          if (Path(p).parent / "test_cases.csv").exists()]
    df = pd.concat(fr, ignore_index=True)
    for c, v in (("dataset", "brats"), ("tag", ""), ("shift", "none"), ("shift_strength", 0.0), ("client_cap", 0),
                 ("cap_control", "none"), ("model", "dynunet")):
        if c not in df:
            df[c] = v
        df[c] = df[c].fillna(v)
    df["tag"] = df["tag"].astype(str).replace("nan", "")
    return df[(df.dataset == "brats") & (df.model == "dynunet")]


def p_fmt(p):
    return "" if p is None or np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def paired(a: pd.Series, b: pd.Series):
    j = pd.concat([a, b], axis=1, join="inner").dropna()
    d = j.iloc[:, 0] - j.iloc[:, 1]
    p = wilcoxon(j.iloc[:, 0], j.iloc[:, 1]).pvalue if len(j) > 5 and (d != 0).any() else np.nan
    return d.mean(), p, int((d > 0).sum()), len(j)


def shift_section(df):
    x = df[df.tag == "shiftexp"]
    if x.empty:
        return ["## Shift experiment", "", "No runs yet.", ""]
    key = ["case", "fold"]
    conds = sorted({(s, float(v)) for s, v in zip(x["shift"], x["shift_strength"])}, key=lambda t: (t[0] != "none", t))
    L = ["## Shift experiment (shuffled hospitals, one injected difference)", "",
         "Per-case paired tests; gap = local head minus local stem.", "",
         "| Injected | Strength | Cases | Head − stem | p | Norm − FedAvg+ft | p | Head − FedAvg+ft | p | Stem − FedAvg+ft | p |",
         "| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |"]
    gaps = {}
    for s, v in conds:
        c = x[(x["shift"] == s) & (x.shift_strength == v)]
        m = lambda name: c[c.method == name].set_index(key).dice_mean  # noqa: E731
        try:
            g = paired(m("out_local_1"), m("in_local_1"))
            gaps[(s, v)] = (m("out_local_1") - m("in_local_1")).dropna()
            nrm, hd, st = (paired(m(n), m("fedavg+ft")) for n in ("norm_local", "out_local_1", "in_local_1"))
        except (KeyError, ValueError):
            continue
        L.append(f"| {s} | {v:g} | {g[3]} | {g[0]:+.4f} | {p_fmt(g[1])} | {nrm[0]:+.4f} | {p_fmt(nrm[1])} "
                 f"| {hd[0]:+.4f} | {p_fmt(hd[1])} | {st[0]:+.4f} | {p_fmt(st[1])} |")
    ctrl = gaps.get(("none", 0.0))
    if ctrl is not None:
        L += ["", "Change in head − stem gap relative to no injected shift (paired by case):", "",
              "| Injected | Strength | Δ gap | p |", "| --- | --: | --: | --: |"]
        for (s, v), g in gaps.items():
            if s == "none":
                continue
            d, p, _, n = paired(g, ctrl)
            L.append(f"| {s} | {v:g} | {d:+.4f} | {p_fmt(p)} |")
    return L + [""]


def cap_section(df):
    capx = df[(df.tag == "capexp") & df.site.isin(BIG) & (df.cap_control == "none")]
    if capx.empty:
        return ["## Size experiment", "", "No runs yet.", ""]
    folds = sorted(int(f) for f in capx.fold.unique())
    full = df[(df.tag == "") & (df.het == "site") & (df.seed == 0) & df.fold.isin(folds)
              & df.site.isin(BIG) & (df.client_cap == 0)]
    full = full[full.method.isin(capx.method.unique())].assign(client_cap=10**6)
    x = pd.concat([capx, full], ignore_index=True)
    key = ["case", "fold"]
    caps = sorted(x.client_cap.unique())
    lab = lambda c: "full" if c == 10**6 else str(int(c))  # noqa: E731
    L = ["## Size experiment (two large hospitals capped; rest unchanged)", "",
         f"Test cases of {', '.join(BIG)}, folds {folds}. Δ = method minus FedAvg+ft at the same cap.", "",
         "| Training cases | " + " | ".join(m for m in sorted(x.method.unique()) if m != "fedavg+ft") + " |",
         "| --- |" + " --: |" * (x.method.nunique() - 1)]
    trend = {}
    for c in caps:
        y = x[x.client_cap == c]
        ref = y[y.method == "fedavg+ft"].set_index(key).dice_mean
        cells = []
        for m in sorted(x.method.unique()):
            if m == "fedavg+ft":
                continue
            d, p, _, n = paired(y[y.method == m].set_index(key).dice_mean, ref)
            cells.append(f"{d:+.3f}" + ("*" if not np.isnan(p) and p < 0.05 else ""))
            trend.setdefault(m, []).append((c, d))
        L.append(f"| {lab(c)} | " + " | ".join(cells) + " |")
    L += ["", "\\* p < 0.05 (paired Wilcoxon). Trend of Δ with training cases (Spearman, cap as rank):", ""]
    for m, pts in trend.items():
        pts = [(c, d) for c, d in pts if not np.isnan(d)]
        if len(pts) >= 3:
            rho, p = spearmanr([c for c, _ in pts], [d for _, d in pts])
            L.append(f"- `{m}`: rho = {rho:+.2f} (p = {p_fmt(p)})")
    return L + [""]


def cap_control_section(df):
    """Capping cuts information, SGD steps per round and aggregation weight at once.

    steps: capped hospitals keep their uncapped steps per epoch; weight: they keep
    their uncapped aggregation weight; both: only the information is cut.
    """
    x = df[(df.tag == "capexp") & df.site.isin(BIG)]
    ctl = x[x.cap_control != "none"]
    if ctl.empty:
        return ["## Size experiment: controls", "", "No runs yet.", ""]
    key = ["case", "fold"]
    L = ["## Size experiment: controls for SGD steps and aggregation weight", "",
         "Δ = method minus FedAvg+ft under the same cap and control, on the capped hospitals' test cases "
         "(folds with runs under every control shown). 'none' is the plain cap from the table above.", "",
         "| Cap | Method | Control | Cases | Dice | Δ vs FedAvg+ft | p |", "| --: | --- | --- | --: | --: | --: | --: |"]
    for c in sorted(ctl.client_cap.unique()):
        y = x[x.client_cap == c]
        folds = sorted(set.intersection(*[set(y[y.cap_control == k].fold) for k in y.cap_control.unique()]))
        y = y[y.fold.isin(folds)]
        for m in sorted(y.method.unique()):
            for k in ("none", "steps", "weight", "both"):
                z = y[(y.cap_control == k)]
                d = z[z.method == m].set_index(key).dice_mean
                if d.empty:
                    continue
                ref = z[z.method == "fedavg+ft"].set_index(key).dice_mean
                dl, p, _, n = paired(d, ref) if m != "fedavg+ft" and not ref.empty else (np.nan, np.nan, 0, len(d))
                L.append(f"| {int(c)} | `{m}` | {k} | {len(d)} | {d.mean():.4f} | "
                         f"{'' if np.isnan(dl) else f'{dl:+.4f}'} | {p_fmt(p)} |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results/final/experiments")
    a = ap.parse_args()
    df = load(a.runs)
    L = ["# Controlled experiments", ""] + shift_section(df) + cap_section(df) + cap_control_section(df)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "experiments.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
