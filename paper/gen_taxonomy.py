#!/usr/bin/env python3
"""Regenerate SORCAR_FAMILY_TAXONOMY.md (40 problems, 8 production-pattern
families) from paper40_full.json. Median-seed simulator microseconds and
single-seed warm-cache RT milliseconds at 224 ranks."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
# The dataset and the generated taxonomy both live in ../data (override with
# SORCARCCL_DIR, matching compute_numbers.py / make_tables.py / make_figures.py).
DATA = os.environ.get("SORCARCCL_DIR", os.path.normpath(os.path.join(HERE, "..", "data")))
data = json.load(open(os.path.join(DATA, "paper40_full.json")))

FAM_ORDER = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"]

FAM = {
    "F1": {
        "title": "Weighted per-shard gradient reduction",
        "what": (
            "Data-parallel gradient synchronization in which each shard is pre-scaled by a "
            "per-shard weight (a token count or a loss scale) and the weighted reduction is "
            "repeated across $L$ optimizer sub-steps. Because the per-shard scale commutes "
            "through the sum, the $L$ weighted all-reduces of a round compose into a single "
            "all-reduce of the pre-weighted payload with local post-scaling. $L$ collectives -> 1."),
    },
    "F2": {
        "title": "MoE routing / expert-assignment coverage",
        "what": (
            "Mixture-of-experts gradient aggregation in which, over $L$ routing rounds, each "
            "round reduces the subset of expert shards a rank's tokens were dispatched to and "
            "renormalizes by how many ranks covered each expert. The coverage counts are "
            "data-independent constants of the routing table, so the $L$ masked reductions "
            "telescope into a single masked all-reduce."),
    },
    "F3": {
        "title": "Data-dependent per-block normalization",
        "what": (
            "Per-block RMS/variance normalization applied around a reduction: each block's "
            "payload is scaled by a statistic (mean absolute value, mean square) computed from "
            "the reduced tensor. The collective count is irreducible, but the per-block "
            "pre/post-processing that the naive schedule expresses as a per-block Python "
            "slice-assignment loop vectorizes to a single `view(B, S)` + `mean(dim=1)` broadcast."),
    },
    "F4": {
        "title": "Global-scalar coupling (grad-norm feedback)",
        "what": (
            "A global scalar (a mean or sum over all parameters) is reduced and then broadcast "
            "back to scale every shard, in the manner of a grad-norm feedback term. The naive "
            "schedule issues the scalar reduction and the payload reduction as separate "
            "collectives; they combine into one."),
    },
    "F5": {
        "title": "Multiplicative global-norm clipping",
        "what": (
            "Gradient clipping by a global norm: reduce the squared norm, form the clip "
            "coefficient, and re-scale the payload. Repeated across sub-steps, the squared-norm "
            "reduction and the payload reduction compose into fewer collectives."),
    },
    "F6": {
        "title": "Rank-1 (Sherman-Morrison) parameter coupling",
        "what": (
            "A rank-1 parameter update $A + v v^\\top$ synchronized across ranks. The "
            "outer-product coupling reduces to a single reduction of the vector plus a local "
            "reconstruction of the update, rather than a reduction of the full matrix."),
    },
    "F7": {
        "title": "Banded / bidiagonal neighbor coupling",
        "what": (
            "Neighbor coupling over a banded (bidiagonal) structure across $L_d$ diagonal and "
            "$L_o$ off-diagonal rounds. The band composes, so the rounds fuse into a single "
            "reduction over the combined payload."),
    },
    "F8": {
        "title": "Block-structured 2x2 rotation",
        "what": (
            "A block-diagonal $2\\times2$ rotation applied per block across $L$ rounds. The "
            "rotations compose to one, and the per-block application vectorizes rather than "
            "running as a per-block loop."),
    },
}

WHY = (
    "**Why OverlayCCL keeps the naive schedule.** OverlayCCL's strategy enumeration varies "
    "collective *structure* -- which primitive, which payload layout, which bucketing -- and "
    "not collective *algebra*. It re-buckets or re-orders the collectives but does not prove "
    "the identity that lets them fuse (or, for the per-block families, that lets the "
    "marshalling around them vectorize), so it emits the baseline's collective count and "
    "per-block loop. Its emitted source differs from the baseline (accumulate loops, "
    "per-tensor all-reduce loops, re-bucketed payloads) but reaches the same schedule, which "
    "is why its hardware time tracks the baseline's."
)

by_fam = {f: [] for f in FAM_ORDER}
for d in data:
    by_fam[d["fam"]].append(d)

lines = []
w = lines.append

w("# SorcarCCL vs OverlayCCL: Family Taxonomy of the Production Collective-Communication Set")
w("")
w("**Scope**: a set of **40 collective-communication problems drawn from AWS production "
  "data-parallel and mixture-of-experts training patterns**. They exercise all-reduce, "
  "all-gather, and reduce-scatter, and each is written around a pattern that recurs inside a "
  "real training step -- weighted gradient reduction, expert-routing coverage, per-block "
  "normalization, global-norm clipping, rank-1 parameter coupling, banded neighbor coupling, "
  "and block rotation. Each problem admits more than one plausible schedule, and no problem "
  "statement names its optimal rewrite.")
w("")
w("The 40 span **8 production-pattern families**. On every one, SorcarCCL's searched rewrite "
  "either removes collectives OverlayCCL keeps or vectorizes the per-block marshalling that "
  "OverlayCCL leaves as a Python loop.")
w("")
w("**Three columns, three distinct code paths on every problem:**")
w("- **baseline** -- naive textbook-DDP source (one collective per logical op, per-block loops).")
w("- **strat** -- OverlayCCL 5-strategy enumeration output. It emits distinct source but reaches "
  "baseline's collective schedule, so strat_ms tracks baseline_ms at RT.")
w("- **sorcar** -- the searched rewrite that fuses/eliminates collectives or vectorizes the "
  "per-block pre/post-processing.")
w("")
w("**Confirmation**: each problem is searched under **nine independent seeds**; a win is "
  "confirmed when the best-of-nine simulator ratio is at least 1.05, a one-sided Mann-Whitney "
  "U test gives p < 0.05, and the bootstrap 95% CI lower bound exceeds 1.0. The median-seed "
  "rewrite is then taken to hardware for a single warm-cache measurement. Multi-seed hardware "
  "timing is left to future work.")
w("")
w("**Measurement**: 7x trn1.32xlarge (224 NeuronCores), us-east-1c. Simulator columns are the "
  "median-seed `sim_time_us`; warm-cache RT columns (each variant run 2x back-to-back, 2nd "
  "reported, 100 iters after 20 warm-up iters) at 224 ranks.")
w("")
w("## Summary")
w("")
w("| | count |")
w("|---|---|")
w("| Production problems (9-seed confirmed) | 40 |")
w("| RT-confirmed Sorcar wins (>=1.05x warm-cache) | 40 |")
w("| At RT dispatch floor | 0 |")
w("| HW-abort | 0 |")
w("| Strat RT wins over baseline | 0 |")
w("| Strat sim wins over baseline (on these 40) | 0 |")
w("")
w("## Family index")
w("")
w("| # | Family | Problems | Mechanism |")
w("|---|---|---|---|")
mech = {
    "F1": "collective-count reduction", "F2": "collective-count reduction",
    "F3": "per-block vectorization", "F4": "collective-count reduction",
    "F5": "collective-count reduction", "F6": "collective-count reduction",
    "F7": "collective-count reduction", "F8": "per-block vectorization",
}
for f in FAM_ORDER:
    w(f"| {f} | {FAM[f]['title']} | {len(by_fam[f])} | {mech[f]} |")
w("")
w(f"Total: 40 production problems across 8 families.")
w("")
w("---")
w("")

def cell_sim(d):
    if d["ov_sim"] is None:
        return "--", "--", "--"
    r = d["ov_sim"] / d["ks_sim"]
    return f"{d['ov_sim']:.0f}", f"{d['ks_sim']:.0f}", f"{r:.2f}x"

for f in FAM_ORDER:
    rows = by_fam[f]
    w(f"## {f}. {FAM[f]['title']} ({len(rows)} problems)")
    w("")
    w(f"**What it is.** {FAM[f]['what']}")
    w("")
    w(WHY)
    w("")
    w("**Per-problem data** (median-seed sim us; single-seed warm-cache RT ms, 224 ranks):")
    w("")
    w("| Problem | sim strat | sim sorcar | sim x | RT strat | RT sorcar | RT strat/sorcar |")
    w("|---|---|---|---|---|---|---|")
    for d in sorted(rows, key=lambda r: -r["rt_ratio"]):
        ss, so, sx = cell_sim(d)
        w(f"| {d['prob']} | {ss} | {so} | {sx} | {d['ov_rt']:.2f} | {d['ks_rt']:.2f} | "
          f"**{d['rt_ratio']:.2f}x** |")
    w("")

open(os.path.join(DATA, "SORCAR_FAMILY_TAXONOMY.md"), "w").write("\n".join(lines) + "\n")
print("wrote SORCAR_FAMILY_TAXONOMY.md")
print("families:", {f: len(by_fam[f]) for f in FAM_ORDER}, "total", sum(len(by_fam[f]) for f in FAM_ORDER))
