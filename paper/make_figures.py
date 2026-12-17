#!/usr/bin/env python3
"""Draw the results figure of sorcarccl.tex from the result documents.

Reads the same Markdown table as compute_numbers.py and writes
figures/anchors_rt.pdf (single-seed warm-cache hardware speedup of the SorcarCCL
rewrite over the OverlayCCL output on the production problem set, by family).

Usage:
    python3 make_figures.py
"""

import os

import matplotlib  # type: ignore[import-not-found]
import matplotlib.pyplot as plt  # type: ignore[import-not-found]
from compute_numbers import md_tables, num, read, section

matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")

FAMILY_LABEL = {
    "F1": "F1 weighted shard reduction",
    "F2": "F2 MoE routing coverage",
    "F3": "F3 per-block normalization",
    "F4": "F4 global-scalar coupling",
    "F5": "F5 global-norm clipping",
    "F6": "F6 rank-1 coupling",
    "F7": "F7 banded coupling",
    "F8": "F8 block rotation",
}
FAMILY_COLOR = {
    "F1": "#4c72b0", "F2": "#dd8452", "F3": "#55a868", "F4": "#c44e52",
    "F5": "#8172b3", "F6": "#937860", "F7": "#da8bc3", "F8": "#8c8c8c",
}
# One F3 problem exposes an OverlayCCL compile-time pathology (117x); it is a
# confirmed win but is clipped out of the figure's axis so the bars stay legible.
CLIP = 50.0


def anchor_rows() -> list[tuple[str, str, float, float]]:
    """Return (id, family, rt_strat_ms, rt_sorcar_ms) for every problem.

    The id is the sequential per-family label (``F3-2``) used in the paper,
    assigned in table order (descending RT ratio), matching make_tables.py.
    """
    text = read("SORCAR_FAMILY_TAXONOMY.md")
    rows = []
    for fam in FAMILY_LABEL:
        sec = section(text, f"## {fam}.")
        table = next(t for t in md_tables(sec) if t[0][0] == "Problem")
        for i, row in enumerate(table[1:], 1):
            rows.append((f"{fam}-{i}", fam, num(row[4]), num(row[5])))
    return rows


def anchors_figure() -> None:
    """Bar chart of RT strat/sorcar speedup for the production problems."""
    rows = [r for r in anchor_rows() if r[2] / r[3] < CLIP]
    rows.sort(key=lambda r: r[2] / r[3])
    fig, ax = plt.subplots(figsize=(3.4, 1.95))
    xs = range(len(rows))
    ratios = [r[2] / r[3] for r in rows]
    colors = [FAMILY_COLOR[r[1]] for r in rows]
    ax.bar(xs, ratios, color=colors, width=0.8)
    ax.axhline(1.0, color="black", linewidth=0.6)
    ax.axhline(1.05, color="gray", linewidth=0.6, linestyle="--")
    ax.set_ylabel("OverlayCCL ms / SorcarCCL ms", fontsize=7)
    ax.set_xlabel(f"{len(rows)} problems, sorted by speedup", fontsize=7)
    ax.set_xticks([])
    ax.set_ylim(0, 5.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLOR[f]) for f in FAMILY_LABEL]
    ax.legend(handles, FAMILY_LABEL.values(), fontsize=5, frameon=False, loc="upper left",
              ncol=2, columnspacing=1.0, handlelength=1.2, borderaxespad=0.2)
    for x, r, row in zip(xs, ratios, rows):
        if r > 2.5:
            ax.text(x, r + 0.05, row[0], rotation=90, fontsize=4.0, ha="center", va="bottom")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "anchors_rt.pdf"))


def main() -> None:
    """Write the results figure into the figures directory."""
    os.makedirs(OUT, exist_ok=True)
    anchors_figure()


if __name__ == "__main__":
    main()
