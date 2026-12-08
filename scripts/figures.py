"""Paper figures from the five-fold results.

    python scripts/figures.py --cases results/final/all_cases.csv --out results/final/figures

Figure 1: per-hospital Dice gap between keeping the head local and keeping the
stem local, against hospital size, one panel per heterogeneity setting.
Figure 2: Dice change against fine-tuning alone, by hospital size, for each split.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FOLDS = [0, 1, 2, 3, 4]
# Validated categorical palette (light mode), fixed slot order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
SETTINGS = [("site", "Real hospitals,\nall four sequences"),
            ("modality", "Shuffled hospitals,\nsequences missing"),
            ("site_modality", "Real hospitals,\nsequences missing")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TEXT2,
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def site_means(df, het, method):
    x = df[(df.het == het) & (df.method == method) & df.fold.isin(FOLDS)]
    return x.groupby("site").agg(d=("dice_mean", "mean"), n=("n_train_site", "mean"))


def fig_head_vs_stem(df, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, (het, title) in zip(axes, SETTINGS):
        h, s = site_means(df, het, "out_local_1"), site_means(df, het, "in_local_1")
        j = h.join(s, rsuffix="_s")
        gap = j.d - j.d_s
        ax.axhline(0, color=TEXT2, lw=0.8, zorder=1)
        ax.scatter(j.n, gap, s=26, color=SERIES[0], edgecolor="white", linewidth=1.2, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([3, 10, 30, 100, 300])
        ax.set_xticklabels(["3", "10", "30", "100", "300"])
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.text(0.97, 0.96, f"mean {gap.mean():+.3f}\nhead better at {int((gap > 0).sum())}/{len(gap)}",
                transform=ax.transAxes, fontsize=8, color=TEXT, va="top", ha="right")
        ax.set_xlabel("Training cases per hospital")
    axes[0].set_ylabel("Dice: local head − local stem")
    fig.tight_layout(w_pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig1_head_vs_stem.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_size_cost(df, out: Path):
    methods = [("norm_local", "normalization", "o"), ("out_local_1", "head", "s"),
               ("in_local_1", "stem", "^"), ("encoder_local", "encoder", "D"),
               ("decoder_local", "decoder", "v"), ("local", "everything (local)", "X")]
    bins, labels = [0, 10, 30, 10**6], ["≤10", "11–30", ">30"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
    for ax, (het, title) in zip(axes, SETTINGS):
        ref = site_means(df, het, "fedavg+ft")
        counts = pd.cut(ref.n, bins, labels=labels).value_counts().reindex(labels)
        ax.axhline(0, color=TEXT2, lw=0.8, zorder=1)
        for i, (m, name, mk) in enumerate(methods):
            x = site_means(df, het, m).join(ref, rsuffix="_r")
            x["size"] = pd.cut(x.n, bins, labels=labels)
            y = x.groupby("size", observed=False).apply(lambda g: (g.d - g.d_r).mean()).reindex(labels)
            ax.plot(range(3), y.values, color=SERIES[i], lw=2, marker=mk, ms=6,
                    markeredgecolor="white", markeredgewidth=1.0, label=name, zorder=3)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{l}\n({c} sites)" for l, c in zip(labels, counts.values)])
        ax.set_xlim(-0.25, 2.25)
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.set_xlabel("Training cases per hospital")
    axes[0].set_ylabel("Dice change vs FedAvg + fine-tuning")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, title="Kept local", loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.10), fontsize=8, title_fontsize=8, handlelength=1.6,
               columnspacing=1.0)
    fig.tight_layout(w_pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig2_size_cost.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="results/final/brats_both_seeds/cases_seed_averaged.csv")
    ap.add_argument("--out", default="results/final/figures")
    ap.add_argument("--dataset", default="brats")
    ap.add_argument("--tag", default="", help="only runs with this --tag (e.g. fg for KiTS)")
    a = ap.parse_args()
    df = pd.read_csv(a.cases)
    if "model" in df:          # the study network only; other networks: scripts/controls.py
        df = df[df["model"].fillna("dynunet") == "dynunet"]
    if "dataset" in df:
        df = df[df["dataset"].fillna("brats") == a.dataset]
    df = df[(df["tag"].fillna("").astype(str) if "tag" in df else "") == a.tag]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_head_vs_stem(df, out)
    fig_size_cost(df, out)
    print(f"wrote {out}/fig1_head_vs_stem.(pdf|png), fig2_size_cost.(pdf|png)")


if __name__ == "__main__":
    main()
