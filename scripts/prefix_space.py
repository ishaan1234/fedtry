"""PLayer-FL against the best configuration of its own search space and of ours.

PLayer-FL federates a prefix of the network and keeps the rest local. Three
questions are kept apart:

1. selection: does PLayer-FL's one-epoch rule pick the best prefix split?
   (PLayer-FL vs the best prefix split chosen on validation)
2. search space: is the best split a prefix split at all?
   (best prefix vs best unrestricted split, both chosen on validation)
3. ceilings: the same with the choice made on the test set (oracle; not a
   valid procedure, only an upper bound).

Choices are made per fold, from that fold's validation Dice (case-weighted over
hospitals), and scored on that fold's test cases, so selection never sees test
data. "Per hospital" lets every hospital pick its own split on its own
validation cases. Seed 0 only (every candidate has it); no fine-tuning.

    python scripts/prefix_space.py --runs results/runs --out results/final/prefix_space.md
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pflseg.model import BLOCKS  # noqa: E402

PREFIX = ["fedavg"] + [f"out_local_{k}" for k in range(1, 10)] + ["local"]
SAME = {"decoder_local": "out_local_5", "encoder_local": "in_local_5"}   # identical splits
NOT_SPLITS = ("playerfl", "ditto", "fedprox", "centralized", "+alt", "+ft")
SOURCES = {"brats": "", "isles": "", "kits": "fg"}


def prefix_name(local_blocks) -> str:
    """Named split equal to keeping these blocks local (PLayer-FL's choice)."""
    loc = tuple(b for b in BLOCKS if b in set(local_blocks))
    for k in range(1, 10):
        if loc == BLOCKS[10 - k:]:
            return f"out_local_{k}"
    return "fedavg" if not loc else "local"


def load(runs: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Test cases, per-site validation Dice of each run's final models, PLayer-FL choices."""
    tests, vals, choices = [], [], {}
    for s in glob.glob(f"{runs}/*/summary.json"):
        d = Path(s).parent
        if not (d / "test_cases.csv").exists() or not (d / "val_log.csv").exists():
            continue
        cfg = json.loads((d / "config.json").read_text())
        t = pd.read_csv(d / "test_cases.csv")
        if t.empty:
            continue
        t["dataset"] = t["dataset"].fillna("brats") if "dataset" in t else "brats"
        t["tag"] = t["tag"].fillna("").astype(str) if "tag" in t else ""
        t["model"] = t["model"].fillna("dynunet") if "model" in t else "dynunet"
        if "shift" in t and (t["shift"].fillna("none") != "none").any():
            continue
        if "client_cap" in t and (t["client_cap"].fillna(0) != 0).any():
            continue
        if cfg.get("modality_seed", -1) not in (-1, cfg.get("data_seed", 0)):
            continue
        method = t.method.iloc[0]
        key = (t.dataset.iloc[0], t.tag.iloc[0], t.model.iloc[0], cfg["het"], method, int(cfg["fold"]), int(cfg["seed"]))
        v = pd.read_csv(d / "val_log.csv")
        v = v[pd.to_numeric(v.val_dice, errors="coerce").notna()].astype({"val_dice": float})
        best = v.groupby("site").val_dice.max()
        ft = d / "finetune_log.csv"
        if ft.exists():
            f = pd.read_csv(ft)
            f = f[pd.to_numeric(f.val_dice, errors="coerce").notna()].astype({"val_dice": float})
            best = pd.concat([best, f.groupby("site").val_dice.max()], axis=1).max(axis=1)
        n_val = {k: c["n_val"] for k, c in cfg["clients"].items()}
        vals += [dict(zip(("dataset", "tag", "model", "het", "method", "fold", "seed"), key),
                      site=k, val=float(x), n_val=n_val.get(k, 0)) for k, x in best.items()]
        tests.append(t.assign(het=cfg["het"], fold=int(cfg["fold"]), seed=int(cfg["seed"])))
        if "playerfl" in cfg:
            choices[key] = cfg["playerfl"]
    return pd.concat(tests, ignore_index=True), pd.DataFrame(vals), choices


def p_fmt(p):
    return "" if p is None or np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def compare(a: pd.Series, b: pd.Series):
    j = pd.concat([a, b], axis=1, join="inner").dropna()
    d = j.iloc[:, 0] - j.iloc[:, 1]
    p = wilcoxon(j.iloc[:, 0], j.iloc[:, 1]).pvalue if len(j) > 5 and (d != 0).any() else np.nan
    return d.mean(), p, len(j)


def select(test, val, cands, folds, per_site):
    """Per-case Dice of the procedure that picks among cands on validation, and its picks."""
    out, picks = [], []
    for f in folds:
        vf = val[(val.fold == f) & val.method.isin(cands)]
        g = vf.assign(w=vf.val * vf.n_val).groupby("method")[["w", "n_val"]].sum()
        glob_pick = (g.w / g.n_val.replace(0, np.nan)).idxmax()
        picks.append(glob_pick)
        tf = test[(test.fold == f) & test.method.isin(cands)]
        for site, ts in tf.groupby("site"):
            pick = glob_pick
            if per_site:
                vs = vf[(vf.site == site) & (vf.n_val > 0)]
                if not vs.empty:
                    pick = vs.loc[vs.val.idxmax(), "method"]
            out.append(ts[ts.method == pick])
    return pd.concat(out).set_index(["case", "fold"]).dice_mean, picks


def oracle(test, cands):
    m = test[test.method.isin(cands)].groupby("method").dice_mean.mean().idxmax()
    return test[test.method == m].set_index(["case", "fold"]).dice_mean, m


def section(test, val, choices, ds, tag, het):
    mine = {k: c for k, c in sorted(choices.items())
            if k[:3] == (ds, tag, "dynunet") and k[3] == het and k[4] == "playerfl" and k[6] == 0}
    T = test[(test.het == het)]
    V = val[(val.het == het)]
    folds = sorted(T.fold.unique())
    cover = T.groupby("method").fold.nunique()
    full = set(cover[cover == len(folds)].index)
    splits = {m for m in full if not any(s in m for s in NOT_SPLITS)}
    pref = sorted({SAME.get(m, m) for m in splits} & set(PREFIX), key=PREFIX.index)
    unres = sorted({SAME.get(m, m) for m in splits})
    T = T.assign(method=T.method.replace(SAME)).drop_duplicates(["method", "case", "fold"])
    V = V.assign(method=V.method.replace(SAME)).drop_duplicates(["method", "site", "fold"])
    L = [f"## {ds} / {het}", "",
         f"Prefix splits available on all {len(folds)} folds: {', '.join(f'`{m}`' for m in pref)} "
         f"({len(pref)} of {len(PREFIX)}). Unrestricted: {len(unres)} splits.", ""]
    if len(pref) < 2:
        return L + ["Too few prefix splits to compare.", ""]
    rows = []
    pfl = T[T.method == "playerfl"].set_index(["case", "fold"]).dice_mean if "playerfl" in full else None
    if pfl is not None:
        ch = [prefix_name(c["local_blocks"]) for c in mine.values()]
        rows.append(("PLayer-FL (its own rule)", pfl, ", ".join(f"`{c}`" for c in ch)))
    bp, pk = select(T, V, pref, folds, False)
    rows.append(("Best prefix split, chosen on validation", bp, ", ".join(f"`{c}`" for c in pk)))
    bph, _ = select(T, V, pref, folds, True)
    rows.append(("Best prefix split per hospital, on validation", bph, ""))
    bu, pk = select(T, V, unres, folds, False)
    rows.append(("Best unrestricted split, chosen on validation", bu, ", ".join(f"`{c}`" for c in pk)))
    buh, _ = select(T, V, unres, folds, True)
    rows.append(("Best unrestricted split per hospital, on validation", buh, ""))
    op, m1 = oracle(T, pref)
    rows.append(("Prefix ceiling (best on test)", op, f"`{m1}`"))
    ou, m2 = oracle(T, unres)
    rows.append(("Unrestricted ceiling (best on test)", ou, f"`{m2}`"))
    if "fedavg+ft" in full:
        rows.append(("FedAvg + fine-tuning (reference)", T[T.method == "fedavg+ft"].set_index(["case", "fold"]).dice_mean, ""))
    L += ["| Procedure | Cases | Dice | vs best prefix (val) | p | vs PLayer-FL | p | Choice per fold |",
          "| --- | --: | --: | --: | --: | --: | --: | --- |"]
    for name, s, ch in rows:
        d1, p1, _ = compare(s, bp)
        d2, p2, _ = compare(s, pfl) if pfl is not None else (np.nan, np.nan, 0)
        f = lambda d: "" if np.isnan(d) or abs(d) < 1e-12 else f"{d:+.4f}"  # noqa: E731
        L.append(f"| {name} | {len(s)} | {s.mean():.4f} | {f(d1)} | {p_fmt(p1) if abs(d1) > 1e-12 else ''} | "
                 f"{f(d2)} | {p_fmt(p2) if not np.isnan(d2) and abs(d2) > 1e-12 else ''} | {ch} |")
    if pfl is not None:
        alt = [c.get("choice_by_threshold", {}) for c in mine.values()]
        if alt:
            L += ["", "PLayer-FL's last federated block by threshold t, per fold: " + "; ".join(
                f"t={t}: " + ", ".join(a[t] for a in alt) for t in alt[0])]
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results/final/prefix_space.md")
    a = ap.parse_args()
    test, val, choices = load(a.runs)
    test, val = test[test.seed == 0], val[val.seed == 0]
    L = ["# PLayer-FL, the prefix-only search space and the unrestricted one", "",
         "Per-case paired Wilcoxon tests; Dice is the mean over regions. See the script's docstring for the "
         "procedures. A prefix split federates the first blocks and keeps the rest local "
         "(`out_local_k`: the last k blocks local).", ""]
    for ds, tag in SOURCES.items():
        t = test[(test.dataset == ds) & (test.tag == tag) & (test.model == "dynunet")]
        v = val[(val.dataset == ds) & (val.tag == tag) & (val.model == "dynunet")]
        for het in ("site", "modality", "site_modality"):
            if (t.het == het).any():
                L += section(t, v, choices, ds, tag, het)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
