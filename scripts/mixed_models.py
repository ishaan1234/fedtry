"""Mixed-effects models for the paper's two main claims.

Outcomes are paired per case (method A minus method B on the same test case,
averaged over seeds), so case-level difficulty cancels; hospitals enter as a
random intercept (statsmodels MixedLM, REML).

Model 1 (where to personalize depends on the heterogeneity):
    gap = Dice(local head) - Dice(local stem)  ~  setting  + (1 | hospital)
Model 2 (personalizing large blocks costs small hospitals):
    cost = Dice(method) - Dice(FedAvg + fine-tuning)
         ~ method * log2(training cases of the hospital)  + (1 | hospital)

    python scripts/mixed_models.py --out results/final/mixed_models.md
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

SOURCES = {"brats": ("results/final/brats_both_seeds/all_cases.csv", ""),
           "kits": ("results/final/kits/all_cases.csv", "fg"),
           "isles": ("results/final/isles/all_cases.csv", "")}


def load(path, tag):
    d = pd.read_csv(path)
    d["tag"] = d["tag"].fillna("").astype(str) if "tag" in d else ""
    return d[d.tag == tag]


def paired(d, het, a, b):
    """Per case, seed-averaged Dice(a) - Dice(b), with hospital and its size."""
    x = d[d.het == het]
    pa = x[x.method == a].groupby(["case", "site"]).dice_mean.mean()
    pb = x[x.method == b].groupby(["case", "site"]).dice_mean.mean()
    n = x[x.method == b].groupby("site").n_train_site.mean()
    out = (pa - pb).dropna().rename("y").reset_index()
    out["n_train"] = out.site.map(n)
    return out


def fit(formula, data, group="site"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm(formula, data, groups=data[group]).fit(reml=True)
    ci = m.conf_int()
    return pd.DataFrame({"coef": m.fe_params, "lo": ci.loc[m.fe_params.index, 0],
                         "hi": ci.loc[m.fe_params.index, 1], "p": m.pvalues[m.fe_params.index]}), m


def table(df, labels=None):
    L = ["| Term | Estimate | 95% CI | p |", "| --- | --: | --: | --: |"]
    for k, r in df.iterrows():
        p = f"{r.p:.1e}" if r.p < 1e-3 else f"{r.p:.3f}"
        L.append(f"| {labels.get(k, k) if labels else k} | {r.coef:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] | {p} |")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final/mixed_models.md")
    a = ap.parse_args()
    L = ["# Mixed-effects models", "",
         "Outcomes are paired per test case and averaged over seeds; random intercept per hospital. "
         "Estimates are in Dice points (0-1 scale).", ""]

    # ---- Model 1: head - stem gap by setting
    L += ["## Model 1: local head minus local stem, by setting", ""]
    for ds in ("brats", "isles"):
        d = load(*SOURCES[ds])
        rows = []
        for het in ("site", "modality", "site_modality"):
            g = paired(d, het, "out_local_1", "in_local_1")
            g["het"] = het
            rows.append(g)
        g = pd.concat(rows)
        g["het"] = pd.Categorical(g.het, ["site", "modality", "site_modality"])
        cell, _ = fit("y ~ 0 + het", g)
        contrast, _ = fit("y ~ C(het, Treatment('site'))", g)
        n_groups = g.site.nunique()
        L += [f"### {ds} ({len(g)} case-setting pairs, {n_groups} hospital groups)", "",
              "Gap within each setting:", ""]
        L += table(cell, {f"het[{h}]": h for h in ("site", "modality", "site_modality")})
        L += ["", "Change relative to real hospitals with all sequences:", ""]
        L += table(contrast.iloc[1:], {k: k.split("[T.")[-1].rstrip("]") for k in contrast.index})
        if n_groups < 6:
            L += ["", f"Only {n_groups} hospital groups: the random intercept is poorly estimated; "
                      "read these as case-level estimates."]
        L.append("")
    # Model 1b: the gap depends on hospital size, so estimate it at a small hospital (8 training
    # cases) and per doubling of size, separately for each setting (BraTS: 23 hospitals).
    d = load(*SOURCES["brats"])
    rows = []
    for het in ("site", "modality", "site_modality"):
        g = paired(d, het, "out_local_1", "in_local_1")
        g["het"] = het
        rows.append(g)
    g = pd.concat(rows)
    g["het"] = pd.Categorical(g.het, ["site", "modality", "site_modality"])
    g["log2n_c"] = np.log2(g.n_train) - 3.0
    res, _ = fit("y ~ 0 + het + het:log2n_c", g)
    diff, _ = fit("y ~ C(het, Treatment('site')) * log2n_c", g)
    L += ["### brats, with hospital size (Model 1b)", "",
          "The gap concentrates in small hospitals, so it is estimated at 8 training cases, with its change "
          "per doubling of hospital size.", "",
          "| Setting | Gap at 8 training cases | 95% CI | p | Slope per doubling | 95% CI | p |",
          "| --- | --: | --: | --: | --: | --: | --: |"]
    pf = lambda p: f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"  # noqa: E731
    for h in ("site", "modality", "site_modality"):
        a0, a1 = res.loc[f"het[{h}]"], res.loc[f"het[{h}]:log2n_c"]
        L.append(f"| {h} | {a0.coef:+.4f} | [{a0.lo:+.4f}, {a0.hi:+.4f}] | {pf(a0.p)} | {a1.coef:+.4f} | "
                 f"[{a1.lo:+.4f}, {a1.hi:+.4f}] | {pf(a1.p)} |")
    L += ["", "Change in the gap at 8 training cases, relative to real hospitals with all sequences:", ""]
    for h in ("modality", "site_modality"):
        r = diff.loc[f"C(het, Treatment('site'))[T.{h}]"]
        L.append(f"- {h}: {r.coef:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}], p = {pf(r.p)}")
    L.append("")

    d = load(*SOURCES["kits"])
    g = paired(d, "site", "out_local_1", "in_local_1")
    cell, _ = fit("y ~ 1", g)
    L += [f"### kits ({len(g)} cases, 6 hospitals; CT only, so one setting)", ""]
    L += table(cell, {"Intercept": "site"}) + [""]

    # ---- Model 2: cost of local blocks vs hospital size
    L += ["## Model 2: cost of each local block against hospital size", "",
          "Slope = change in cost per doubling of the hospital's training cases "
          "(positive: the cost shrinks as hospitals grow).", ""]
    methods = ["norm_local", "out_local_1", "in_local_1", "encoder_local", "decoder_local", "local"]
    for ds, het in (("brats", "site"), ("brats", "site_modality"), ("kits", "site")):
        d = load(*SOURCES[ds])
        rows = []
        for m in methods:
            c = paired(d, het, m, "fedavg+ft")
            c["method"] = m
            rows.append(c)
        c = pd.concat(rows)
        c["log2n"] = np.log2(c.n_train)
        c["method"] = pd.Categorical(c.method, methods)
        res, _ = fit("y ~ 0 + method + method:log2n", c)
        L += [f"### {ds} / {het}", "", "| Kept local | Cost at 8 training cases | 95% CI | Slope per doubling | 95% CI | p (slope) |",
              "| --- | --: | --: | --: | --: | --: |"]
        for m in methods:
            b0 = res.loc[f"method[{m}]"]
            b1 = res.loc[f"method[{m}]:log2n"]
            # cost at n = 8 (log2 = 3): b0 + 3*b1; CI approximated from the two terms' CIs is not exact,
            # so report the intercept-at-8 by refitting on centred size below.
            L.append(f"| {m} | {{c8_{m}}} | | {b1.coef:+.4f} | [{b1.lo:+.4f}, {b1.hi:+.4f}] | "
                     f"{(f'{b1.p:.1e}' if b1.p < 1e-3 else f'{b1.p:.3f}')} |")
        c["log2n_c"] = c.log2n - 3.0
        res8, _ = fit("y ~ 0 + method + method:log2n_c", c)
        text = "\n".join(L)
        for m in methods:
            r = res8.loc[f"method[{m}]"]
            text = text.replace(f"{{c8_{m}}} | |", f"{r.coef:+.4f} | [{r.lo:+.4f}, {r.hi:+.4f}] |")
        L = text.split("\n") + [""]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
