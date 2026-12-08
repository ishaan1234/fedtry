"""Analysis of the two controlled experiments.

shift: hospitals shuffled (all sequences), then one injected difference per run
  (experiments/shift.txt, tag shiftexp). Prediction: the head-minus-stem gap rises
  under label (output-side) shift and falls under intensity (input-side) shift.
cap: the two large hospitals capped to 5-80 training cases, the rest of the
  federation unchanged (experiments/cap.txt, tag capexp); the uncapped point comes
  from the main grid (untagged, same folds and seed). Controls for SGD steps and
  aggregation weight: experiments/capctl.txt.
matched: 128-parameter normalization pair at the input vs output end (matched.txt).
modassign: two more draws of which hospital lacks which sequence (modassign.txt).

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
                 ("cap_control", "none"), ("model", "dynunet"), ("modality_seed", 0)):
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
    L += ["", "\\* p < 0.05 (paired Wilcoxon).", "",
          "Within-case change of Δ from the uncapped hospital to each cap (same test cases, so this is the "
          "effect of the cap itself):", "",
          "| Method | " + " | ".join(lab(c) for c in caps if c != 10**6) + " |", "| --- |" + " --: |" * (len(caps) - 1)]
    full_d = {}
    for m in sorted(x.method.unique()):
        if m == "fedavg+ft":
            continue
        cells = []
        for c in caps:
            y = x[x.client_cap == c]
            dl = (y[y.method == m].set_index(key).dice_mean - y[y.method == "fedavg+ft"].set_index(key).dice_mean).dropna()
            full_d[(m, c)] = dl
        for c in caps:
            if c == 10**6:
                continue
            d, p, _, n = paired(full_d[(m, c)], full_d[(m, 10**6)])
            cells.append(f"{d:+.3f} (p {p_fmt(p)})")
        L.append(f"| `{m}` | " + " | ".join(cells) + " |")
    L += ["", "Trend of Δ with training cases (Spearman over the cap levels, cap as rank; few points, low power):", ""]
    for m, pts in trend.items():
        pts = [(c, d) for c, d in pts if not np.isnan(d)]
        if len(pts) >= 3:
            rho, p = spearmanr([c for c, _ in pts], [d for _, d in pts])
            L.append(f"- `{m}`: rho = {rho:+.2f} (p = {p_fmt(p)})")
    return L + [""]


def matched_section(df):
    """norm_only_stem vs norm_only_dec4: 128 local parameters each, at the input or the output end."""
    x = df[(df.tag == "") & (df.seed == 0) & (pd.to_numeric(df.modality_seed, errors="coerce").fillna(0) == 0)]
    x = x[x.method.isin(["norm_only_stem", "norm_only_dec4", "fedavg", "in_local_1", "out_local_1", "norm_local"])]
    if not (x.method == "norm_only_stem").any():
        return ["## Parameter-matched pair", "", "No runs yet.", ""]
    key = ["case", "fold"]
    L = ["## Parameter-matched pair (128 local parameters each)", "",
         "Normalization of the first block (`norm_only_stem`) vs of the last decoder stage (`norm_only_dec4`); "
         "seed 0, all five folds. Hospitals: where the first is better (hospital means).", "",
         "| Setting | Cases | Stem norm − dec4 norm | p | Hospitals | Stem norm − FedAvg | p | Dec4 norm − FedAvg | p |",
         "| --- | --: | --: | --: | --: | --: | --: | --: | --: |"]
    for het in ("site", "modality", "site_modality"):
        y = x[x.het == het]
        m = lambda name: y[y.method == name].set_index(key).dice_mean  # noqa: E731
        if m("norm_only_stem").empty or m("norm_only_dec4").empty:
            continue
        d, p, _, n = paired(m("norm_only_stem"), m("norm_only_dec4"))
        sd = (m("norm_only_stem") - m("norm_only_dec4")).dropna()
        hs = sd.groupby(y[y.method == "norm_only_stem"].set_index(key).site).mean()
        s, ps, _, _ = paired(m("norm_only_stem"), m("fedavg"))
        o, po, _, _ = paired(m("norm_only_dec4"), m("fedavg"))
        L.append(f"| {het} | {n} | {d:+.4f} | {p_fmt(p)} | {int((hs > 0).sum())}/{len(hs)} | {s:+.4f} | {p_fmt(ps)} "
                 f"| {o:+.4f} | {p_fmt(po)} |")
    return L + [""]


def modassign_section(df):
    """Is the head-versus-stem result a property of one draw of who lacks which sequence?"""
    ms = pd.to_numeric(df.modality_seed, errors="coerce").fillna(0)
    x = df[(df.tag == "") & (df.seed == 0) & df.fold.isin([0, 1, 2])].assign(ms=ms)
    if not (x.ms > 0).any():
        return ["## Missing-sequence assignments", "", "No runs yet.", ""]
    key = ["case", "fold"]
    L = ["## Missing-sequence assignments (who lacks which sequence, redrawn)", "",
         "Seed 0, folds 0–2. Assignment 0 is the main grid. Δ gap: within-case change of head − stem from real "
         "hospitals with all sequences (`site`) to the same hospitals with sequences missing.", "",
         "| Setting | Assignment | Cases | Head − stem | p | Δ gap vs all sequences | p | Norm − FedAvg+ft | p "
         "| Stem − FedAvg+ft | p |",
         "| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |"]
    base = x[(x.het == "site") & (x.ms == 0)]
    bm = lambda name: base[base.method == name].set_index(key).dice_mean  # noqa: E731
    gap0 = (bm("out_local_1") - bm("in_local_1")).dropna()
    for het in ("site_modality", "modality"):
        for k in sorted(x[x.het == het].ms.unique()):
            y = x[(x.het == het) & (x.ms == k)]
            m = lambda name: y[y.method == name].set_index(key).dice_mean  # noqa: E731
            if m("out_local_1").empty or m("in_local_1").empty:
                continue
            g, p, _, n = paired(m("out_local_1"), m("in_local_1"))
            gap = (m("out_local_1") - m("in_local_1")).dropna()
            dg, pg, _, _ = paired(gap, gap0) if het == "site_modality" else (np.nan, np.nan, 0, 0)
            nr, pn, _, _ = paired(m("norm_local"), m("fedavg+ft"))
            st, pst, _, _ = paired(m("in_local_1"), m("fedavg+ft"))
            L.append(f"| {het} | {int(k)} | {n} | {g:+.4f} | {p_fmt(p)} | "
                     f"{'' if np.isnan(dg) else f'{dg:+.4f}'} | {p_fmt(pg)} | {nr:+.4f} | {p_fmt(pn)} | {st:+.4f} | {p_fmt(pst)} |")
    L += ["", "Mixed models at a hospital with 8 training cases (one row per case, random intercept per hospital, "
          "size = log2 training cases centred at 8):", "",
          "| Assignment | Head − stem, sequences missing | 95% CI | p | Change from all sequences | 95% CI | p |",
          "| --: | --: | --- | --: | --: | --- | --: |"]
    def frame(y):
        a_ = y[y.method == "out_local_1"].set_index(key)
        b_ = y[y.method == "in_local_1"].set_index(key)
        j = a_[["dice_mean", "site", "n_train_site"]].join(b_[["dice_mean"]], rsuffix="_b", how="inner")
        return pd.DataFrame({"y": j.dice_mean - j.dice_mean_b, "site": j.site,
                             "size_c": np.log2(j.n_train_site) - 3}).reset_index()
    b0 = frame(base).set_index("case")
    for k in sorted(x[x.het == "site_modality"].ms.unique()):
        g = frame(x[(x.het == "site_modality") & (x.ms == k)])
        o = g.set_index("case")
        ch = pd.DataFrame({"y": o.y - b0.y, "site": b0.site, "size_c": b0.size_c}).dropna().reset_index()
        cells = []
        for data in (g, ch):
            c, lo, hi, p = mixed(data)
            cells.append(f"{c:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p_fmt(p)}")
        L.append(f"| {int(k)} | " + " | ".join(cells) + " |")
    return L + [""]


def mixed(data):
    """Intercept of y ~ size_c + (1 | site): the estimate at 8 training cases."""
    import warnings

    import statsmodels.formula.api as smf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm("y ~ size_c", data, groups=data["site"]).fit(reml=True)
    ci = m.conf_int()
    return m.fe_params["Intercept"], ci.loc["Intercept", 0], ci.loc["Intercept", 1], m.pvalues["Intercept"]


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
    L = (["# Controlled experiments", ""] + shift_section(df) + cap_section(df) + cap_control_section(df)
         + matched_section(df) + modassign_section(df))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "experiments.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
