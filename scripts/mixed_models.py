"""Mixed-effects models for the paper's two main claims.

Every model has exactly one row per test case: outcomes are paired per case
(method A minus method B on the same case, seeds averaged), each setting and each
method is fitted separately, and differences between settings are taken within
case before modelling. Hospitals (clients) enter as a random intercept
(statsmodels MixedLM, REML). Size is log2(training cases of the case's client),
centred at 8 cases, so intercepts are effects at a small hospital.

Model 1  gap  = Dice(local head) - Dice(local stem)            ~ 1 [+ size] + (1 | client), per setting
Model 1c Δgap = gap(sequences missing) - gap(real hospitals)    ~ 1 [+ size] + (1 | hospital), per case
Model 2  cost = Dice(method) - Dice(FedAvg + fine-tuning)      ~ size + (1 | client), per method

    python scripts/mixed_models.py --out results/final/mixed_models.md
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

SOURCES = {"brats": ("results/final/brats_both_seeds/cases_seed_averaged.csv", ""),
           "kits": ("results/final/kits/cases_seed_averaged.csv", "fg"),
           "isles": ("results/final/isles/cases_seed_averaged.csv", "")}
HETS = ("site", "modality", "site_modality")


def load(path, tag):
    d = pd.read_csv(path)
    d["tag"] = d["tag"].fillna("").astype(str) if "tag" in d else ""
    d["model"] = d["model"].fillna("dynunet") if "model" in d else "dynunet"
    return d[(d.tag == tag) & (d.model == "dynunet")]


def paired(d, het, a, b):
    """One row per case: Dice(a) - Dice(b), with the case's client and that client's size."""
    x = d[d.het == het]
    pa = x[x.method == a].groupby(["case", "site"]).dice_mean.mean()
    pb = x[x.method == b].groupby(["case", "site"]).dice_mean.mean()
    n = x[x.method == b].groupby("site").n_train_site.mean()
    out = (pa - pb).dropna().rename("y").reset_index()
    out["size_c"] = np.log2(out.site.map(n)) - 3.0
    return out


def fit(formula, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm(formula, data, groups=data["site"]).fit(reml=True)
    ci = m.conf_int()
    return {k: (m.fe_params[k], ci.loc[k, 0], ci.loc[k, 1], m.pvalues[k]) for k in m.fe_params.index}


def fmt(r):
    c, lo, hi, p = r
    if not np.isfinite(lo) or not np.isfinite(p) or (hi - lo) > 10:
        return f"{c:+.4f} | not estimable | "
    return f"{c:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {(f'{p:.1e}' if p < 1e-3 else f'{p:.3f}')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final/mixed_models.md")
    a = ap.parse_args()
    L = ["# Mixed-effects models", "",
         "One row per test case in every model (seeds averaged, settings and methods fitted separately, "
         "differences between settings taken within case). Random intercept per client; estimates in Dice "
         "points on a 0-1 scale. 'At 8 cases' = estimate for a client with 8 training cases; 'all cases' = "
         "intercept-only model (each case weighted, so large hospitals dominate).", ""]

    # ---- Model 1: head - stem, per setting
    L += ["## Model 1: local head minus local stem", ""]
    for ds in ("brats", "isles", "kits"):
        d = load(*SOURCES[ds])
        hets = [h for h in HETS if (d.het == h).any()]
        L += [f"### {ds}", "", "| Setting | Cases | Clients | All cases | 95% CI | p | At 8 cases | 95% CI | p | "
              "Per doubling of size | 95% CI | p |", "| --- | --: | --: |" + " --: |" * 9]
        gaps = {}
        for h in hets:
            g = paired(d, h, "out_local_1", "in_local_1")
            gaps[h] = g
            r0 = fit("y ~ 1", g)
            r1 = fit("y ~ size_c", g)
            L.append(f"| {h} | {len(g)} | {g.site.nunique()} | {fmt(r0['Intercept'])} | "
                     f"{fmt(r1['Intercept'])} | {fmt(r1['size_c'])} |")
        if "site" in gaps:
            L += ["", "Model 1c: change in the gap, taken within each case (vs real hospitals, all sequences):", "",
                  "| Compared with | Cases | All cases | 95% CI | p | At 8 cases | 95% CI | p |",
                  "| --- | --: |" + " --: |" * 6]
            base = gaps["site"].set_index("case")
            for h in ("site_modality", "modality"):
                if h not in gaps:
                    continue
                o = gaps[h].set_index("case")
                j = pd.DataFrame({"y": o.y - base.y, "site": base.site, "size_c": base.size_c}).dropna().reset_index()
                r0 = fit("y ~ 1", j)
                r1 = fit("y ~ size_c", j)
                note = "" if h == "site_modality" else " (clients differ between settings; size of the real hospital)"
                L.append(f"| {h}{note} | {len(j)} | {fmt(r0['Intercept'])} | {fmt(r1['Intercept'])} |")
        if d.site.nunique() < 6:
            L += ["", f"{ds}: only {d.site.nunique()} client groups, so the random intercept is poorly "
                      "estimated; treat these as case-level estimates."]
        L.append("")

    # ---- Model 2: cost of each local block
    L += ["## Model 2: cost of each local block against FedAvg + fine-tuning", "",
          "Fitted separately per method. Positive slope: the cost shrinks as clients grow.", ""]
    methods = ["norm_local", "out_local_1", "in_local_1", "encoder_local", "decoder_local", "local"]
    for ds, het in (("brats", "site"), ("brats", "site_modality"), ("kits", "site"), ("isles", "site_modality")):
        d = load(*SOURCES[ds])
        L += [f"### {ds} / {het}", "", "| Kept local | Cases | At 8 cases | 95% CI | p | Per doubling of size | 95% CI | p |",
              "| --- | --: |" + " --: |" * 6]
        for m in methods:
            c = paired(d, het, m, "fedavg+ft")
            if c.empty:
                continue
            r = fit("y ~ size_c", c)
            L.append(f"| {m} | {len(c)} | {fmt(r['Intercept'])} | {fmt(r['size_c'])} |")
        L.append("")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
