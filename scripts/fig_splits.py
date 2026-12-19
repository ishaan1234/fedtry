"""Schematic of the network's ten blocks and the main splits (paper Figure 1).

    python scripts/fig_splits.py --out results/final/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

SHARED, LOCAL, TEXT, TEXT2 = "#257de0", "#f47230", "#191919", "#666666"
BLOCKS = ["stem", "enc1", "enc2", "enc3", "bottle-\nneck", "dec1", "dec2", "dec3", "dec4", "head"]
ROWS = [  # name, local blocks (indices), normalization-only stripe
    ("FedAvg (nothing local)", [], False),
    ("Local head (FedPer, FedRep)", [9], False),
    ("Local stem (LG-FedAvg)", [0], False),
    ("Local normalization (FedBN)", [], True),
    ("Local decoder", [5, 6, 7, 8, 9], False),
    ("Local encoder", [0, 1, 2, 3, 4], False),
    ("Fully local", list(range(10)), False),
    ("Prefix split out_local_k (PLayer-FL's space)", [7, 8, 9], False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/final/figures")
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    w, h, gap = 0.82, 0.62, 1.0
    x0 = 4.6
    for i, b in enumerate(BLOCKS):
        ax.text(x0 + i * gap + w / 2, len(ROWS) + 0.25, b, ha="center", va="bottom", fontsize=7, color=TEXT2)
    for r, (name, local, norm) in enumerate(ROWS):
        y = len(ROWS) - 1 - r
        ax.text(x0 - 0.25, y + h / 2, name, ha="right", va="center", fontsize=8, color=TEXT)
        for i in range(10):
            c = LOCAL if i in local else SHARED
            ax.add_patch(Rectangle((x0 + i * gap, y), w, h, facecolor=c, edgecolor="white", linewidth=0.8))
            if norm:
                ax.add_patch(Rectangle((x0 + i * gap, y), w, 0.16, facecolor=LOCAL, edgecolor="none"))
    ax.text(x0 + 9 * gap + w + 0.2, 0.31, "k = 3 shown;\nk = 1 to 9", ha="left", va="center", fontsize=7, color=TEXT2)
    ax.add_patch(Rectangle((x0, -1.0), 0.4, 0.3, facecolor=SHARED))
    ax.text(x0 + 0.5, -0.85, "shared (averaged by the server)", va="center", fontsize=7.5, color=TEXT)
    ax.add_patch(Rectangle((x0 + 5.6, -1.0), 0.4, 0.3, facecolor=LOCAL))
    ax.text(x0 + 6.1, -0.85, "kept local at each hospital", va="center", fontsize=7.5, color=TEXT)
    ax.set_xlim(-0.2, x0 + 10 * gap + 1.4)
    ax.set_ylim(-1.2, len(ROWS) + 0.9)
    ax.axis("off")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig0_splits.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {out}/fig0_splits.(pdf|png)")


if __name__ == "__main__":
    main()
