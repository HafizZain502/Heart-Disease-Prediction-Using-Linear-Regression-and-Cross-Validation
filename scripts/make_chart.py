"""Draw the README chart from results/metrics.json (run evaluate.py first)."""
import json
from pathlib import Path

import numpy as np

from chart_style import render

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "results" / "metrics.json").read_text())
lin = np.array(m["held_out"]["test_scores"]["Linear regression"])
n_out = int(((lin < 0) | (lin > 1)).sum())
bins = np.arange(-0.25, 1.30, 0.05)


def draw(ax, c):
    counts, edges = np.histogram(lin, bins=bins)
    for left, right, n in zip(edges[:-1], edges[1:], counts):
        outside = right <= 0 + 1e-9 or left >= 1 - 1e-9
        ax.bar(left, n, width=right - left, align="edge",
               color=c["exception"] if outside else c["accent"],
               edgecolor=c["surface"], linewidth=1.5)
    for x in (0, 1):
        ax.axvline(x, color=c["ink"], lw=1.2, ls="--")
    top = counts.max()
    ax.text(-0.02, top * 0.95, f"below 0:\n{int((lin < 0).sum())}", ha="right", va="top",
            fontsize=11, color=c["ink"])
    ax.text(1.02, top * 0.95, f"above 1:\n{int((lin > 1).sum())}", ha="left", va="top",
            fontsize=11, color=c["ink"])
    ax.set_xlabel("Linear-regression output for a 0/1 label")
    ax.set_ylabel("Test patients")
    ax.set_xlim(-0.3, 1.3)
    ax.grid(axis="x", visible=False)


render(draw, "linear-outputs", ROOT / "assets",
       title=f"{n_out} of {len(lin)} linear predictions fall outside 0-1",
       subtitle="Held-out predictions from a straight-line fit to HeartDisease (0 or 1)")
