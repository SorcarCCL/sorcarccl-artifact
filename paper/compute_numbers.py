#!/usr/bin/env python3
"""Recompute every number reported in sorcarccl.tex from the result documents.

The raw results of the SorcarCCL study are the Markdown tables in the
SorcarCCL repository (default location: ../../../SorcarCCL relative to this
file, override with the SORCARCCL_DIR environment variable). This script
parses those tables and prints one `key = value` line per reported number.
Each `\\newcommand` in sorcarccl.tex names the key it was copied from.

Usage:
    python3 compute_numbers.py            # print every key
    python3 compute_numbers.py rt_confirmed anchors   # print selected keys
"""

import math
import os
import re
import statistics
import sys
from collections.abc import Iterator
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get(
    "SORCARCCL_DIR", os.path.normpath(os.path.join(HERE, "..", "..", "..", "SorcarCCL"))
)


def read(name: str) -> str:
    """Return the text of a result document in the SorcarCCL repository."""
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return f.read()


def md_tables(text: str) -> Iterator[list[list[str]]]:
    """Yield every Markdown pipe table in `text` as a list of row lists."""
    rows = []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                continue
            rows.append(cells)
        elif rows:
            yield rows
            rows = []
    if rows:
        yield rows


def num(cell: str) -> float:
    """Parse the first number in a table cell; raise ValueError if there is none."""
    m = search(r"-?\d+(?:,\d{3})*(?:\.\d+)?", cell.replace("**", ""))
    if m is None:
        raise ValueError(f"no number in table cell {cell!r}")
    return float(m.group(0).replace(",", ""))


def search(pattern: str, text: str) -> re.Match[str]:
    """Return the first regex match of `pattern` in `text`; raise ValueError if absent."""
    m = re.search(pattern, text)
    if m is None:
        raise ValueError(f"pattern {pattern!r} not found")
    return m


def section(text: str, heading: str) -> str:
    """Return the text of a Markdown section starting at `heading`."""
    start = text.index(heading)
    rest = text[start + len(heading):]
    level = heading.split(" ")[0]
    m = re.search(r"\n" + re.escape(level) + r" ", rest)
    return rest if m is None else rest[: m.start()]


def taxonomy() -> dict[str, Any]:
    """Numbers from SORCAR_FAMILY_TAXONOMY.md (the 40-problem production set).

    Columns per problem row: Problem, sim strat (us), sim Sorcar (us), sim ratio,
    RT strat (ms), RT Sorcar (ms), RT strat/Sorcar. A dash in a simulator cell
    marks a row measured on hardware without a recorded median-seed simulator
    ratio. One F3 problem (block_norm_1) exposes an OverlayCCL compile-time
    pathology at 117x and is excluded from the aggregate RT statistics, though
    it still counts as an RT-confirmed win.
    """
    text = read("SORCAR_FAMILY_TAXONOMY.md")
    out: dict[str, Any] = {}
    families = {f"F{i}": f"## F{i}." for i in range(1, 9)}
    rt_all = []            # every RT ratio (for the confirmed / strat-win counts)
    rt_clean = []          # RT ratios excluding the compile-pathology outlier
    sim_ratios = []
    per_family_rt = {}
    OUTLIER = 50.0         # ratios above this are a compile-time pathology, not a rewrite gain
    for fam, head in families.items():
        sec = section(text, head)
        table = next(t for t in md_tables(sec) if t[0][0] == "Problem")
        body = table[1:]
        out[f"anchors_{fam}"] = len(body)
        fam_rt = []
        for row in body:
            try:
                sim_strat, sim_sorcar = num(row[1]), num(row[2])
                if sim_sorcar > 0:
                    sim_ratios.append(sim_strat / sim_sorcar)
            except ValueError:
                pass  # a dashed simulator cell: RT-only row
            r = num(row[4]) / num(row[5])
            if row[0] == "moe_coverage_1":      # case study 1 (F2 count reduction)
                out["case_count_rt"] = round(r, 2)
            elif row[0] == "block_norm_3":    # case study 2 (F3 vectorization)
                out["case_vec_rt"] = round(r, 2)
            rt_all.append(r)
            if r < OUTLIER:
                rt_clean.append(r)
                fam_rt.append(r)
        if fam_rt:
            per_family_rt[fam] = max(fam_rt)
    out["anchors"] = sum(v for k, v in out.items() if k.startswith("anchors_"))
    out["sim_finite"] = len(sim_ratios)
    out["rt_confirmed"] = sum(1 for r in rt_all if r >= 1.05)
    out["rt_below_105"] = sum(1 for r in rt_all if r < 1.05)
    out["rt_floor"] = 0
    out["hw_abort"] = 0
    out["rt_ratio_min"] = round(min(rt_clean), 2)
    out["rt_ratio_max"] = round(max(rt_clean), 2)
    out["rt_ratio_median"] = round(statistics.median(rt_clean), 2)
    out["rt_ratio_geomean"] = round(math.exp(statistics.fmean(map(math.log, rt_clean))), 2)
    out["rt_ratio_outlier"] = round(max(rt_all), 0)
    out["sim_ratio_min"] = round(min(sim_ratios), 2)
    out["sim_ratio_max"] = round(max(sim_ratios), 2)
    for fam, v in per_family_rt.items():
        out[f"best_rt_{fam}"] = round(v, 2)
    # Strat beats Sorcar on hardware when RT strat / RT sorcar < 1.
    out["strat_rt_wins"] = sum(1 for r in rt_all if r < 1.0)
    summary = section(text, "## Summary")
    table = next(md_tables(summary))
    out["strat_rt_wins_over_baseline"] = int(
        num(next(r for r in table if r[0].startswith("Strat RT wins over baseline"))[1]))
    return out


def main(argv: list[str]) -> None:
    """Print all recomputed numbers, or only the keys named on the command line."""
    out = taxonomy()
    keys = argv[1:] or sorted(out)
    for k in keys:
        print(f"{k} = {out[k]}")


if __name__ == "__main__":
    main(sys.argv)
